import argparse
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import Tensor
from datasets import load_dataset
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from embeddings import l2_normalize
from eval_tinystories import distinct_n
from sample_bridge import _predict_endpoint, decode_states, integrate_bridge, make_split_ts, repair_pass
from spherical_dit import SphericalDiT

_ASCII_TABLE = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."})


def _clean_ascii(text: str) -> str:
    return text.translate(_ASCII_TABLE).encode("ascii", "ignore").decode("ascii")


@torch.no_grad()
def gpt2_ppl_batched(texts: list[str], g2_mod, g2_tok, device: torch.device, bsz: int = 16) -> float:
    total_nll = 0.0
    total_toks = 0
    valid = [t for t in texts if t.strip()]
    for i in range(0, len(valid), bsz):
        enc = g2_tok(valid[i : i + bsz], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        ids, attn = enc["input_ids"], enc["attention_mask"]
        logits = g2_mod(input_ids=ids, attention_mask=attn).logits
        nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="none")
        mask = attn[:, 1:].float()
        total_nll += float((nll.view(mask.shape) * mask).sum())
        total_toks += int(mask.sum())
    return math.exp(total_nll / max(total_toks, 1))


@torch.no_grad()
def eval_heldout_denoising(
    model: SphericalDiT,
    emb_norm: Tensor,
    tok: Tokenizer,
    margs: dict,
    ep_mode: str,
    device: torch.device,
) -> None:
    ds_va = load_dataset("roneneldan/TinyStories", split="validation[:400]")
    raw_texts = [_clean_ascii(t) for t in ds_va["text"]] if margs.get("ascii_clean", False) else ds_va["text"]
    pad_id = tok.token_to_id("<PAD>")
    seq_len = margs["seq_len"]
    seqs = [enc.ids[:seq_len] for enc in tok.encode_batch(raw_texts) if len(enc.ids) >= seq_len][:64]
    if len(seqs) < 16:
        seqs = [
            (enc.ids[:seq_len] + [pad_id] * max(seq_len - len(enc.ids), 0))
            for enc in tok.encode_batch(raw_texts[:64])
        ]
    gt = torch.tensor(seqs, dtype=torch.long, device=device)
    x1 = emb_norm[gt]
    v_size, d_dim = emb_norm.shape
    sigma = margs.get("sigma", 0.05)
    inv_sqrt_d = 1.0 / math.sqrt(d_dim)

    g = torch.Generator(device=device).manual_seed(1234)
    x0 = torch.randn(x1.shape, device=device, generator=g) * inv_sqrt_d
    eps = torch.randn(x1.shape, device=device, generator=g) * inv_sqrt_d

    print("\n=== Held-Out Denoising CE (Contextual vs Token-Local Bayes) & Endpoint Calibration ===", flush=True)
    for t_val in [0.05, 0.10, 0.15, 0.20, 0.27, 0.35, 0.50]:
        x_t = (1.0 - t_val) * x0 + t_val * x1 + sigma * math.sqrt(t_val * (1.0 - t_val)) * eps
        v_t = ((1.0 - t_val) ** 2 + (sigma ** 2) * t_val * (1.0 - t_val)) / d_dim
        loc_logits = (t_val / v_t) * torch.einsum("bld,vd->blv", x_t, emb_norm)
        ce_loc = float(F.cross_entropy(loc_logits.reshape(-1, v_size), gt.reshape(-1)))

        s_b = torch.full((gt.shape[0],), t_val, device=device)
        t_eval_b = torch.full((gt.shape[0],), 0.99, device=device) if ep_mode == "none" else s_b
        if ep_mode == "cat-posterior":
            ctx_logits = model.forward_logits(x_t, s_b, s_b)
            probs = torch.softmax(ctx_logits.float(), dim=-1)
            m_pred = torch.einsum("blv,vd->bld", probs.to(emb_norm.dtype), emb_norm)
        else:
            m_pred = _predict_endpoint(model, emb_norm, x_t, s_b, t_eval_b, endpoint_mode=ep_mode, vfm=margs.get("vfm", False))
            ctx_logits = torch.einsum("bld,vd->blv", l2_normalize(m_pred), emb_norm) / 0.1

        ce_ctx_tok = F.cross_entropy(ctx_logits.reshape(-1, v_size), gt.reshape(-1), reduction="none").reshape(gt.shape)
        ce_ctx = float(ce_ctx_tok.mean())
        ce_tail = float(ce_ctx_tok[:, 16:].mean()) if gt.shape[1] > 16 else ce_ctx
        acc_ctx = float((ctx_logits.argmax(dim=-1) == gt).float().mean())
        acc_loc = float((loc_logits.argmax(dim=-1) == gt).float().mean())
        m_norm = float(torch.linalg.vector_norm(m_pred, dim=-1).mean())
        cos_x1 = float(F.cosine_similarity(m_pred, x1, dim=-1).mean())
        print(
            f"  t={t_val:4.2f} | ce_loc={ce_loc:.3f} ce_ctx={ce_ctx:.3f} (tail>=16={ce_tail:.3f}, dCtx={ce_loc-ce_ctx:+.3f}) | "
            f"acc_loc={acc_loc:.3f} acc_ctx={acc_ctx:.3f} | ||m_pred||={m_norm:.3f} cos(m,x1)={cos_x1:.3f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description="Standardized N=64 SBLM evaluation suite")
    p.add_argument("--ckpt-dir", type=str, required=True)
    p.add_argument("--ckpt-name", type=str, default="latest.pt")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--show-n", type=int, default=10)
    p.add_argument("--with-heuristics", action="store_true")
    p.add_argument("--repair-passes", type=int, default=3)
    p.add_argument("--repair-t", type=float, default=0.30)
    args_cli = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(16)
    ckpt_dir = Path(args_cli.ckpt_dir)
    ckpt = torch.load(ckpt_dir / args_cli.ckpt_name, map_location=device, weights_only=False)
    tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    margs = ckpt["args"]
    ep_mode = margs.get("endpoint_mode", "end-mse" if margs.get("endpoint_only", False) else "none")
    seq_len = margs["seq_len"]
    pad_id = tok.token_to_id("<PAD>")

    model = SphericalDiT(
        emb_dim=margs["emb_dim"],
        h_dim=margs["hidden_dim"],
        depth=margs["depth"],
        n_heads=margs["n_heads"],
        seq_len=seq_len,
        qk_norm=margs["qk_norm"],
        vocab_size=(margs["vocab_size"] if ep_mode == "cat-posterior" else 0),
    ).to(device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()
    emb_norm = l2_normalize(ckpt["emb_weight"].to(device))
    v_size, d_dim = emb_norm.shape

    n_ref = min(margs.get("dataset_size", 20000), 20000)
    ds_tr = load_dataset("roneneldan/TinyStories", split=f"train[:{n_ref}]")
    tr_texts = [_clean_ascii(t) for t in ds_tr["text"]] if margs.get("ascii_clean", False) else ds_tr["text"]
    tr_enc = tok.encode_batch(tr_texts)
    counts = torch.zeros(v_size, dtype=torch.float32, device=device)
    ref_rows = torch.full((min(len(tr_enc), 1000), seq_len), pad_id, dtype=torch.long, device=device)
    for i, enc in enumerate(tr_enc):
        for tid in enc.ids[:seq_len]:
            counts[tid] += 1.0
        if i < 1000:
            t_slice = enc.ids[:seq_len]
            ref_rows[i, : len(t_slice)] = torch.tensor(t_slice, dtype=torch.long, device=device)
    tr_set = set(tuple(r) for r in ref_rows.tolist())

    tok_probs = counts / counts.sum().clamp_min(1.0)
    log_prior = torch.log((counts + 1e-3) / (counts.sum() + 1e-3 * v_size))
    rare_mask = tok_probs < 1.56e-5
    freq_mask = tok_probs >= 3.9e-4

    hemi_cos = float("nan")
    if rare_mask.any() and freq_mask.any():
        mu_r = l2_normalize(emb_norm[rare_mask].mean(dim=0, keepdim=True))
        mu_f = l2_normalize(emb_norm[freq_mask].mean(dim=0, keepdim=True))
        hemi_cos = float(mu_r @ mu_f.T)

    g2_tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    if g2_tok.pad_token is None:
        g2_tok.pad_token = g2_tok.eos_token
    g2_mod = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(device).eval()

    print(
        f"Checkpoint: {ckpt_dir} | step={ckpt.get('step')} | ep_mode={ep_mode} freeze={margs.get('freeze_emb', False)} "
        f"| V={v_size} E={d_dim} H={margs['hidden_dim']} L={seq_len} | hemi_cos={hemi_cos:+.4f}",
        flush=True,
    )

    ts_24_8 = make_split_ts(24, 8, split_t=0.35)
    t_eval_mode = "diag" if ep_mode != "none" else "end"

    def run_sampler(name: str, stochastic: bool, drift_mode: str, sde_mode: str):
        g = torch.Generator(device=device).manual_seed(args_cli.seed)
        x_init = torch.randn((args_cli.batch_size, seq_len, d_dim), device=device, generator=g) / math.sqrt(d_dim)
        x_fin = integrate_bridge(
            model,
            emb_norm,
            x_init,
            ts_24_8,
            sigma=margs.get("sigma", 0.05),
            stochastic=stochastic,
            generator=g,
            vfm=margs.get("vfm", False),
            t_eval_mode=t_eval_mode,
            endpoint_mode=ep_mode,
            drift_mode=drift_mode,
            sde_mode=sde_mode,
        )
        routes = [("cosine", decode_states(x_fin, emb_norm))]
        if ep_mode == "cat-posterior":
            t_end = torch.full((args_cli.batch_size,), float(ts_24_8[-1].item()), device=device)
            ids_post = torch.argmax(model.forward_logits(x_fin, t_end, t_end), dim=-1)
            routes.append(("posterior", ids_post))

        r_norms = torch.linalg.vector_norm(x_fin, dim=-1)
        unres = float((r_norms < 0.90).float().mean())
        for rname, ids in routes:
            texts = [tok.decode(r) for r in ids.tolist()]
            ppl = gpt2_ppl_batched(texts, g2_mod, g2_tok, device)
            d2 = distinct_n(texts, 2)
            d3 = distinct_n(texts, 3)
            rare_f = float(rare_mask[ids].float().mean())
            exact = sum(1 for row in ids.tolist() if tuple(row) in tr_set)
            ovlp = sum((ids[b] == ref_rows).float().mean(dim=-1).max().item() for b in range(ids.shape[0])) / ids.shape[0]
            print(
                f"{name + '_' + rname:28s} | PPL={ppl:7.2f} | D2={d2:.4f} D3={d3:.4f} | unres={unres:.3f} ||x||={r_norms.mean():.3f} | rare={rare_f:.4f} | ovlp={ovlp:.3f} exact={exact}/{ids.shape[0]}",
                flush=True,
            )
            n_show = args_cli.show_n if name == "EndEuler24_8" else 2
            for si in range(min(n_show, len(texts))):
                print(f"  ex{si}: {texts[si][:220]!r}", flush=True)
        return x_fin, routes[0][1]

    print("\n=== Primary Raw Generations (No Unigram Prior, No Repair) ===", flush=True)
    x_fin_euler, ids_raw = run_sampler("EndEuler24_8", False, "end-euler", "cond-bridge")
    run_sampler("PFODE24_8", False, "pf-ode", "cond-bridge")
    run_sampler("EulerMaruyama24_8", True, "bridge-sde", "euler-maruyama")
    run_sampler("ApproxBridgeSDE24_8", True, "bridge-sde", "cond-bridge")

    eval_heldout_denoising(model, emb_norm, tok, margs, ep_mode, device)

    if args_cli.with_heuristics:
        print("\n=== Optional Heuristic Decoders (Adaptive Prior + Repair) ===", flush=True)
        ids_ada = decode_states(x_fin_euler, emb_norm, log_prior=log_prior, prior_tau=0.10, prior_thresh=0.98, prior_width=0.10)
        texts = [tok.decode(r) for r in ids_ada.tolist()]
        print(f"EndEuler24_8_adapt           | PPL={gpt2_ppl_batched(texts, g2_mod, g2_tok, device):7.2f} | D2={distinct_n(texts,2):.4f}", flush=True)
        cur_ids = ids_ada
        g_rep = torch.Generator(device=device).manual_seed(args_cli.seed + 1000)
        for k in range(1, args_cli.repair_passes + 1):
            cur_ids, _ = repair_pass(
                model,
                emb_norm,
                cur_ids,
                t_rep=args_cli.repair_t,
                n_steps=14,
                sigma=margs.get("sigma", 0.05),
                generator=g_rep,
                log_prior=log_prior,
                prior_tau=0.10,
                prior_thresh=0.98,
                prior_width=0.10,
                t_eval_mode=t_eval_mode,
            )
            r_texts = [tok.decode(r) for r in cur_ids.tolist()]
            print(f"Repair_t{args_cli.repair_t:.2f}_x{k}              | PPL={gpt2_ppl_batched(r_texts, g2_mod, g2_tok, device):7.2f} | D2={distinct_n(r_texts,2):.4f}", flush=True)


if __name__ == "__main__":
    main()
