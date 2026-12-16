import argparse
import copy
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from bridge_loss import loss_core
from embeddings import l2_normalize
from sample_bridge import make_split_ts, sample_bridge
from spherical_dit import SphericalDiT
from stiefel_muon import MuonConfig, configure_optimizers
from train_dit import train_chunk


_ASCII_TABLE = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."})


def _clean_ascii(text: str) -> str:
    return text.translate(_ASCII_TABLE).encode("ascii", "ignore").decode("ascii")


def parse_args():
    p = argparse.ArgumentParser(
        description="Train Spherical Schrödinger Bridge + Slim-LSD DiT on TinyStories (PyTorch)"
    )
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--emb-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--dataset-size", type=int, default=20000)
    p.add_argument("--save-samples", type=str, default="")
    p.add_argument("--checkpoint-dir", type=str, default="")
    p.add_argument("--init-from", type=str, default="")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--optimizer", choices=["adamw", "stiefel-muon", "muon"], default="adamw")
    p.add_argument("--muon-lr-scale", type=float, default=0.25)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--qk-norm", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--diag-frac", type=float, default=0.875)
    p.add_argument("--logit-mean", type=float, default=0.0)
    p.add_argument("--logit-std", type=float, default=1.0)
    p.add_argument("--ce-time-pow", type=float, default=2.0)
    p.add_argument("--ascii-clean", action="store_true")
    p.add_argument("--pack-docs", action="store_true")
    p.add_argument("--vfm", action="store_true")
    p.add_argument("--endpoint-mode", choices=["none", "end-mse", "cat-posterior"], default="none")
    p.add_argument("--time-schedule", choices=["logit-normal", "ctx-mix"], default="logit-normal")
    p.add_argument("--ctx-mix-prob", type=float, default=0.65)
    p.add_argument("--ctx-low", type=float, default=0.10)
    p.add_argument("--ctx-high", type=float, default=0.27)
    p.add_argument("--low-t-prob", type=float, default=0.0)
    p.add_argument("--low-t-max", type=float, default=0.05)
    p.add_argument("--eps-t", type=float, default=1e-2)
    p.add_argument("--unif-weight", type=float, default=0.3)
    p.add_argument("--freeze-emb", action="store_true")
    return p.parse_args()


def make_warmup_cosine_lr(
    optimizer: torch.optim.Optimizer,
    lr: float,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    init_ratio = 0.1
    end_ratio = 0.05

    def lr_lambda(step: int) -> float:
        if step < warmup_steps and warmup_steps > 0:
            return init_ratio + (1.0 - init_ratio) * (step / warmup_steps)
        decay_steps = max(total_steps - warmup_steps, 1)
        progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_ratio + (1.0 - end_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"Device: {device} | Config: {vars(args)}")

    ds = load_dataset("roneneldan/TinyStories", split=f"train[:{args.dataset_size}]")
    texts = [_clean_ascii(t) for t in ds["text"]] if args.ascii_clean else ds["text"]
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    tok_path = (ckpt_dir / "tokenizer.json") if ckpt_dir is not None else None
    if args.resume and tok_path is not None and tok_path.exists():
        tokenizer = Tokenizer.from_file(str(tok_path))
    else:
        tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=args.vocab_size, special_tokens=["<PAD>", "<UNK>", "<EOS>"]
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
    pad_id = tokenizer.token_to_id("<PAD>")
    eos_id = tokenizer.token_to_id("<EOS>")

    encoded = tokenizer.encode_batch(texts)
    if args.pack_docs:
        stream: list[int] = []
        for enc in encoded:
            stream.extend(enc.ids)
            if eos_id is not None:
                stream.append(eos_id)
        n_seqs = len(stream) // args.seq_len
        all_ids = np.asarray(stream[: n_seqs * args.seq_len], dtype=np.int64).reshape(
            n_seqs, args.seq_len
        )
    else:
        all_ids = np.full((len(encoded), args.seq_len), pad_id, dtype=np.int64)
        for idx, enc in enumerate(encoded):
            toks = enc.ids[: args.seq_len]
            all_ids[idx, : len(toks)] = toks
    all_ids_t = torch.from_numpy(all_ids).to(device)
    flat_counts = torch.bincount(all_ids_t.reshape(-1), minlength=args.vocab_size).float()
    tok_probs = flat_counts / flat_counts.sum().clamp_min(1.0)
    log_prior = torch.log((flat_counts + 1e-3) / (flat_counts.sum() + 1e-3 * args.vocab_size))
    rare_vocab_mask = tok_probs < 1.56e-5
    freq_vocab_mask = tok_probs >= 3.9e-4

    torch.manual_seed(67)
    gen = torch.Generator(device=device).manual_seed(67)

    emb_init = l2_normalize(torch.randn((args.vocab_size, args.emb_dim), device=device, generator=gen))
    emb_weight = nn.Parameter(emb_init, requires_grad=not args.freeze_emb)

    model = SphericalDiT(
        emb_dim=args.emb_dim,
        h_dim=args.hidden_dim,
        depth=args.depth,
        n_heads=args.n_heads,
        seq_len=args.seq_len,
        qk_norm=args.qk_norm,
        vocab_size=(args.vocab_size if args.endpoint_mode == "cat-posterior" else 0),
    ).to(device)
    muon_cfg = None
    if args.optimizer == "stiefel-muon":
        muon_cfg = MuonConfig(geometry="stiefel", lr_scale=args.muon_lr_scale)
    elif args.optimizer == "muon":
        muon_cfg = MuonConfig(geometry="euclidean", lr_scale=args.muon_lr_scale)

    optimizers = configure_optimizers(model, emb_weight, lr=args.lr, muon_cfg=muon_cfg)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    core_fn = torch.compile(loss_core) if args.compile else None

    warmup = min(2000, args.steps // 10)
    schedulers = [
        make_warmup_cosine_lr(opt, lr=args.lr, warmup_steps=warmup, total_steps=args.steps)
        for opt in optimizers
    ]

    chunk_size = min(args.eval_every, args.steps)
    n_chunks = args.steps // chunk_size
    start_chunk = 1
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if not (args.resume and tok_path is not None and tok_path.exists()):
            tokenizer.save(str(ckpt_dir / "tokenizer.json"))
        latest_ckpt = ckpt_dir / "latest.pt"
        if args.resume and latest_ckpt.exists():
            ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
            state_dict = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
            getattr(model, "_orig_mod", model).load_state_dict(state_dict)
            ema_model.load_state_dict(ckpt["ema_model"])
            emb_weight.data.copy_(ckpt["emb_weight"])
            for opt, state in zip(optimizers, ckpt["optimizers"], strict=True):
                opt.load_state_dict(state)
            for sched, state in zip(schedulers, ckpt["schedulers"], strict=True):
                sched.load_state_dict(state)
            if "gen_state" in ckpt:
                gen.set_state(ckpt["gen_state"].cpu())
            start_chunk = ckpt["chunk_idx"] + 1
            print(f"Resumed from {latest_ckpt} at step {ckpt['step']}", flush=True)
    if args.init_from and start_chunk == 1:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        sd = {k.removeprefix("_orig_mod."): v for k, v in init_ckpt["model"].items()}
        getattr(model, "_orig_mod", model).load_state_dict(sd)
        ema_model.load_state_dict(init_ckpt["ema_model"])
        emb_weight.data.copy_(init_ckpt["emb_weight"])
        print(f"Initialized weights from {args.init_from} (fresh optimizers & LR)", flush=True)

    t_start = time.time()

    for chunk_idx in range(start_chunk, n_chunks + 1):
        loss, (l_diag, l_slim, l_ce, l_unif) = train_chunk(
            model,
            ema_model,
            emb_weight,
            optimizers,
            schedulers,
            all_ids_t,
            args.batch_size,
            chunk_size,
            ema_decay=args.ema_decay,
            generator=gen,
            core_fn=core_fn,
            bf16=args.bf16,
            sigma=args.sigma,
            diag_frac=args.diag_frac,
            logit_mean=args.logit_mean,
            logit_std=args.logit_std,
            ce_time_pow=args.ce_time_pow,
            eps_t=args.eps_t,
            unif_weight=(0.0 if args.freeze_emb else args.unif_weight),
            vfm=args.vfm,
            endpoint_mode=args.endpoint_mode,
            time_schedule=args.time_schedule,
            ctx_mix_prob=args.ctx_mix_prob,
            ctx_low=args.ctx_low,
            ctx_high=args.ctx_high,
            low_t_prob=args.low_t_prob,
            low_t_max=args.low_t_max,
        )
        step = chunk_idx * chunk_size
        elapsed = time.time() - t_start
        cur_lr = schedulers[0].get_last_lr()[0]
        raw_model = getattr(model, "_orig_mod", model)
        out_norm = raw_model.out_proj.weight.detach().float().norm().item()
        hemi_cos = float("nan")
        if rare_vocab_mask.any() and freq_vocab_mask.any():
            en = l2_normalize(emb_weight.detach().float())
            mu_r = l2_normalize(en[rare_vocab_mask].mean(dim=0, keepdim=True))
            mu_f = l2_normalize(en[freq_vocab_mask].mean(dim=0, keepdim=True))
            hemi_cos = float(mu_r @ mu_f.T)
        print(
            f"Step {step:6d} ({elapsed:6.1f}s) | Loss: {loss:.4f} "
            f"(diag={l_diag:.4f}, slim={l_slim:.4f}, ce={l_ce:.4f}, unif={l_unif:.4f}) "
            f"| lr={cur_lr:.2e} out={out_norm:.2f} hemi={hemi_cos:+.3f}",
            flush=True,
        )
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss detected at step {step}; preserving previous checkpoint.")
        if ckpt_dir is not None:
            tmp_ckpt = ckpt_dir / "latest.pt.tmp"
            torch.save(
                {
                    "step": step,
                    "chunk_idx": chunk_idx,
                    "model": raw_model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "emb_weight": emb_weight.detach().cpu(),
                    "optimizers": [opt.state_dict() for opt in optimizers],
                    "schedulers": [sched.state_dict() for sched in schedulers],
                    "gen_state": gen.get_state().cpu(),
                    "args": vars(args),
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_dir / "latest.pt")
            if args.save_every > 0 and step % args.save_every == 0:
                torch.save(
                    {
                        "step": step,
                        "chunk_idx": chunk_idx,
                        "model": raw_model.state_dict(),
                        "ema_model": ema_model.state_dict(),
                        "emb_weight": emb_weight.detach().cpu(),
                        "args": vars(args),
                    },
                    ckpt_dir / f"step_{step}.pt",
                )
        if step % (chunk_size * 2) == 0 or step == args.steps:
            ts_24_8 = make_split_ts(24, 8, split_t=0.35)
            eval_mode = "diag" if args.endpoint_mode != "none" else "end"
            preview_raw, preview_states = sample_bridge(
                ema_model,
                emb_weight,
                batch_size=1,
                seq_len=args.seq_len,
                sigma=args.sigma,
                stochastic=False,
                generator=torch.Generator(device=device).manual_seed(99),
                vfm=args.vfm,
                ts=ts_24_8,
                t_eval_mode=eval_mode,
                endpoint_mode=args.endpoint_mode,
                return_states=True,
            )
            raw_text = tokenizer.decode(preview_raw[0].tolist())
            unres = float((preview_states.norm(dim=-1) < 0.90).float().mean())
            print(f"  [Preview EndEuler24/8 Raw Cosine (unres={unres:.2f})] {raw_text}", flush=True)
            if args.endpoint_mode == "cat-posterior":
                preview_post = sample_bridge(
                    ema_model,
                    emb_weight,
                    batch_size=1,
                    seq_len=args.seq_len,
                    sigma=args.sigma,
                    stochastic=False,
                    generator=torch.Generator(device=device).manual_seed(99),
                    ts=ts_24_8,
                    t_eval_mode=eval_mode,
                    endpoint_mode=args.endpoint_mode,
                    decode_mode="posterior",
                )
                post_text = tokenizer.decode(preview_post[0].tolist())
                print(f"  [Preview EndEuler24/8 Posterior]                 {post_text}", flush=True)
            if ckpt_dir is not None:
                with open(ckpt_dir / "previews.jsonl", "a") as pf:
                    pf.write(json.dumps({"step": step, "loss": loss, "unres": unres, "hemi": hemi_cos, "raw": raw_text}) + "\n")

    ts_24_8 = make_split_ts(24, 8, split_t=0.35)
    eval_mode = "diag" if args.endpoint_mode != "none" else "end"
    sample_cfgs = [
        ("EndEuler_24_8_raw", dict(stochastic=False, ts=ts_24_8, t_eval_mode=eval_mode, endpoint_mode=args.endpoint_mode)),
        ("PFODE_24_8_raw", dict(stochastic=False, ts=ts_24_8, t_eval_mode=eval_mode, endpoint_mode=args.endpoint_mode, drift_mode="pf-ode")),
        ("EulerMaruyama_24_8_raw", dict(stochastic=True, ts=ts_24_8, t_eval_mode=eval_mode, endpoint_mode=args.endpoint_mode, sde_mode="euler-maruyama")),
        ("ApproxBridgeSDE_24_8_raw", dict(stochastic=True, ts=ts_24_8, t_eval_mode=eval_mode, endpoint_mode=args.endpoint_mode, sde_mode="cond-bridge")),
    ]
    if args.endpoint_mode == "cat-posterior":
        sample_cfgs.append(
            ("EndEuler_24_8_posterior", dict(stochastic=False, ts=ts_24_8, t_eval_mode=eval_mode, endpoint_mode=args.endpoint_mode, decode_mode="posterior"))
        )
    samples_by_nfe = {}
    for label, kw in sample_cfgs:
        sample_gen = torch.Generator(device=device).manual_seed(99)
        gen_ids = sample_bridge(
            ema_model,
            emb_weight,
            batch_size=64,
            seq_len=args.seq_len,
            sigma=args.sigma,
            generator=sample_gen,
            vfm=args.vfm,
            **kw,
        )
        texts = [tokenizer.decode(seq) for seq in gen_ids.tolist()]
        samples_by_nfe[label] = texts
        for i, txt in enumerate(texts[:2]):
            print(f"\n--- {label} | Sample {i+1} ---")
            print(txt)

    if args.save_samples:
        with open(args.save_samples, "w") as f:
            json.dump(samples_by_nfe, f, indent=2)
        print(f"\nSaved samples to {args.save_samples}")


if __name__ == "__main__":
    main()
