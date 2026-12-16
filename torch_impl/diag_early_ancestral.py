import argparse
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from embeddings import l2_normalize
from eval_suite import _clean_ascii, gpt2_ppl_batched
from eval_tinystories import distinct_n
from sample_bridge import _ancestral_step, decode_states, integrate_bridge, make_split_ts
from spherical_dit import SphericalDiT


@torch.no_grad()
def summarize_states(mod, emb_norm, x_t, t_val, rare_mask, p_data, gt_ids=None):
    b_size, seq_len, _ = x_t.shape
    s_b = torch.full((b_size,), t_val, device=x_t.device)
    logits = mod.forward_logits(x_t, s_b, s_b).float()
    q = torch.softmax(logits, dim=-1)
    m = torch.einsum("blv,vd->bld", q.to(emb_norm.dtype), emb_norm)
    top_ids = q.argmax(dim=-1)

    ent = float((-q * torch.log(q.clamp_min(1e-12))).sum(dim=-1).mean())
    max_p = float(q.max(dim=-1).values.mean())
    m_norm = float(torch.linalg.vector_norm(m, dim=-1).mean())
    x_norm = float(torch.linalg.vector_norm(x_t, dim=-1).mean())
    x_std = float(x_t.std(unbiased=False).item())
    rare_f = float(rare_mask[top_ids].float().mean())
    uniq_top = int(top_ids.unique().numel())
    kl_pdata = float((q * (torch.log(q.clamp_min(1e-12)) - torch.log(p_data[None, None, :].clamp_min(1e-12)))).sum(dim=-1).mean())

    extra = ""
    if gt_ids is not None:
        v_size = emb_norm.shape[0]
        ce = float(F.cross_entropy(logits.reshape(-1, v_size), gt_ids.reshape(-1)))
        acc = float((top_ids == gt_ids).float().mean())
        extra = f" | ce={ce:.3f} acc={acc:.3f}"
    return (
        f"H(q)={ent:.2f} max_q={max_p:.3f} KL(q||p)={kl_pdata:.2f} | "
        f"||x||={x_norm:.3f} (coord_std={x_std:.4f}) ||m||={m_norm:.3f} | "
        f"rare={rare_f:.4f} uniq={uniq_top:4d}{extra}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, default="/scratch/afrenk/sblm_torch_500k_cat_ctx/ckpt")
    ap.add_argument("--seed", type=int, default=99)
    args_cli = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args_cli.ckpt_dir)
    ckpt = torch.load(ckpt_dir / "latest.pt", map_location=device, weights_only=False)
    tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    margs = ckpt["args"]
    seq_len = margs["seq_len"]
    sigma = margs.get("sigma", 0.05)

    mod = SphericalDiT(
        emb_dim=margs["emb_dim"],
        h_dim=margs["hidden_dim"],
        depth=margs["depth"],
        n_heads=margs["n_heads"],
        seq_len=seq_len,
        qk_norm=margs["qk_norm"],
        vocab_size=margs["vocab_size"],
    ).to(device)
    mod.load_state_dict(ckpt["ema_model"])
    mod.eval()
    emb_norm = l2_normalize(ckpt["emb_weight"].to(device))
    v_size, d_dim = emb_norm.shape
    inv_sqrt_d = 1.0 / math.sqrt(d_dim)

    ds_tr = load_dataset("roneneldan/TinyStories", split="train[:20000]")
    tr_texts = [_clean_ascii(t) for t in ds_tr["text"]] if margs.get("ascii_clean", False) else ds_tr["text"]
    tr_enc = tok.encode_batch(tr_texts)
    pad_id = tok.token_to_id("<PAD>")
    counts = torch.zeros(v_size, dtype=torch.float32, device=device)
    ref_rows = torch.full((1000, seq_len), pad_id, dtype=torch.long, device=device)
    for i, enc in enumerate(tr_enc):
        for tid in enc.ids[:seq_len]:
            counts[tid] += 1.0
        if i < 1000:
            sl = enc.ids[:seq_len]
            ref_rows[i, : len(sl)] = torch.tensor(sl, dtype=torch.long, device=device)
    tr_set = set(tuple(r) for r in ref_rows.tolist())
    p_data = (counts + 1e-3) / (counts.sum() + 1e-3 * v_size)
    rare_mask = (counts / counts.sum()) < 1.56e-5

    ds_va = load_dataset("roneneldan/TinyStories", split="validation[:400]")
    va_texts = [_clean_ascii(t) for t in ds_va["text"]] if margs.get("ascii_clean", False) else ds_va["text"]
    va_seqs = [enc.ids[:seq_len] for enc in tok.encode_batch(va_texts) if len(enc.ids) >= seq_len][:32]
    gt = torch.tensor(va_seqs, dtype=torch.long, device=device)
    x1_va = emb_norm[gt]

    g2_tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    if g2_tok.pad_token is None:
        g2_tok.pad_token = g2_tok.eos_token
    g2_mod = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(device).eval()

    # --- P0.1: Early-time distribution & calibration ---
    print("=== P0.1 Early-Time Calibration: Held-Out Bridge-Corrupted vs Sampled States ===", flush=True)
    eval_ts = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
    g = torch.Generator(device=device).manual_seed(1234)
    x0_va = torch.randn(x1_va.shape, device=device, generator=g) * inv_sqrt_d
    eps_va = torch.randn(x1_va.shape, device=device, generator=g) * inv_sqrt_d

    # Collect sampled trajectories on EndEuler_128 and Ancestral_128 stopping near eval_ts
    def sample_snapshots(mode, n_steps=128):
        g_s = torch.Generator(device=device).manual_seed(args_cli.seed)
        x = torch.randn((32, seq_len, d_dim), device=device, generator=g_s) * inv_sqrt_d
        grid = torch.linspace(0.01, 0.99, n_steps + 1, device=device)
        snaps = {0.01: x.clone()}
        for i in range(grid.numel() - 1):
            sv, tv = float(grid[i]), float(grid[i + 1])
            sb = torch.full((32,), sv, device=device)
            with torch.no_grad():
                q = torch.softmax(mod.forward_logits(x, sb, sb).float(), dim=-1)
                m = torch.einsum("blv,vd->bld", q.to(emb_norm.dtype), emb_norm)
            if mode == "ancestral":
                x = _ancestral_step(x, m, sv, tv, sigma, d_dim, i < grid.numel() - 2, g_s)
            else:
                x = x + (tv - sv) * ((m - x) / max(1.0 - sv, 1e-2))
            for tgt in eval_ts:
                if abs(tv - tgt) < (0.98 / n_steps) * 0.55 and tgt not in snaps:
                    snaps[tgt] = x.clone()
        return snaps

    snaps_euler = sample_snapshots("end-euler", 128)
    snaps_anc = sample_snapshots("ancestral", 128)
    print(f"Ideal data marginal H(p_data)={float(-(p_data * torch.log(p_data)).sum()):.2f}, max_p={float(p_data.max()):.3f}", flush=True)
    for t_val in eval_ts:
        xt_true = (1.0 - t_val) * x0_va + t_val * x1_va + sigma * math.sqrt(max(t_val * (1.0 - t_val), 0.0)) * eps_va
        print(f"t={t_val:5.3f} | TRUE:  {summarize_states(mod, emb_norm, xt_true, t_val, rare_mask, p_data, gt)}", flush=True)
        nearest_e = min(snaps_euler.keys(), key=lambda k: abs(k - t_val))
        nearest_a = min(snaps_anc.keys(), key=lambda k: abs(k - t_val))
        if abs(nearest_e - t_val) < 0.015:
            print(f"        | EULER({nearest_e:.3f}): {summarize_states(mod, emb_norm, snaps_euler[nearest_e], nearest_e, rare_mask, p_data)}", flush=True)
            print(f"        | ANCES({nearest_a:.3f}): {summarize_states(mod, emb_norm, snaps_anc[nearest_a], nearest_a, rare_mask, p_data)}", flush=True)

    # --- P0.2: Partial-corruption completion on cat-ctx (N=32) ---
    print("\n=== P0.2 Partial-Corruption Completion on cat-ctx (N=32) ===", flush=True)
    for t0 in [0.00, 0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.27, 0.35]:
        x_start = (1.0 - t0) * x0_va + t0 * x1_va + sigma * math.sqrt(max(t0 * (1.0 - t0), 0.0)) * eps_va
        grid = torch.linspace(max(t0, 0.01), 0.99, max(24, round(128 * (1.0 - max(t0, 0.01)))) + 1, device=device)
        for s_name, is_sde, s_mode in [("EndEuler", False, "cond-bridge"), ("Ancestral", True, "ancestral")]:
            g_c = torch.Generator(device=device).manual_seed(args_cli.seed)
            xf = integrate_bridge(
                mod, emb_norm, x_start, grid, sigma=sigma, stochastic=is_sde,
                generator=g_c, t_eval_mode="diag", endpoint_mode="cat-posterior",
                drift_mode="end-euler", sde_mode=s_mode,
            )
            te = torch.full((32,), float(grid[-1]), device=device)
            ids = mod.forward_logits(xf, te, te).argmax(dim=-1)
            acc = float((ids == gt).float().mean())
            rare_f = float(rare_mask[ids].float().mean())
            texts = [tok.decode(r) for r in ids.tolist()]
            ppl = gpt2_ppl_batched(texts, g2_mod, g2_tok, device)
            d2 = distinct_n(texts, 2)
            print(f"t0={t0:4.2f} {s_name:9s} | acc={acc:.3f} | PPL={ppl:6.2f} D2={d2:.4f} rare={rare_f:.4f} | {texts[0][:110]!r}", flush=True)

    # --- P0.3: Gaussian Ancestral Sampler vs EndEuler vs PFODE at 32 / 128 / 256 NFE (N=64) ---
    print("\n=== P0.3 Gaussian Ancestral vs EndEuler vs PFODE (N=64, seed=99, Raw) ===", flush=True)
    ts_split = make_split_ts(24, 8, split_t=0.35)
    grid_map = {
        "32_split": ts_split,
        "32_unif":  torch.linspace(0.01, 0.99, 33),
        "128_unif": torch.linspace(0.01, 0.99, 129),
        "256_unif": torch.linspace(0.01, 0.99, 257),
    }
    runs = [
        ("EndEuler_32_split",   "32_split", False, "end-euler", "cond-bridge", False),
        ("PFODE_32_split",      "32_split", False, "pf-ode",    "cond-bridge", False),
        ("Ancestral_32_split",  "32_split", True,  "end-euler", "ancestral",   True),
        ("Ancestral_32_unif",   "32_unif",  True,  "end-euler", "ancestral",   False),
        ("EndEuler_128_unif",   "128_unif", False, "end-euler", "cond-bridge", False),
        ("PFODE_128_unif",      "128_unif", False, "pf-ode",    "cond-bridge", False),
        ("Ancestral_128_unif",  "128_unif", True,  "end-euler", "ancestral",   True),
        ("EndEuler_256_unif",   "256_unif", False, "end-euler", "cond-bridge", False),
        ("Ancestral_256_unif",  "256_unif", True,  "end-euler", "ancestral",   True),
    ]
    for label, gname, is_sde, dmode, smode, show10 in runs:
        g_r = torch.Generator(device=device).manual_seed(args_cli.seed)
        x0 = torch.randn((64, seq_len, d_dim), device=device, generator=g_r) * inv_sqrt_d
        grid = grid_map[gname].to(device)
        xf = integrate_bridge(
            mod, emb_norm, x0, grid, sigma=sigma, stochastic=is_sde, generator=g_r,
            t_eval_mode="diag", endpoint_mode="cat-posterior", drift_mode=dmode, sde_mode=smode,
        )
        te = torch.full((64,), float(grid[-1]), device=device)
        ids_post = mod.forward_logits(xf, te, te).argmax(dim=-1)
        ids_cos = decode_states(xf, emb_norm)
        r_norms = torch.linalg.vector_norm(xf, dim=-1)
        unres = float((r_norms < 0.90).float().mean())
        for rname, ids in [("post", ids_post), ("cos", ids_cos)]:
            texts = [tok.decode(r) for r in ids.tolist()]
            ppl = gpt2_ppl_batched(texts, g2_mod, g2_tok, device)
            d2 = distinct_n(texts, 2)
            d3 = distinct_n(texts, 3)
            rare_f = float(rare_mask[ids].float().mean())
            exact = sum(1 for row in ids.tolist() if tuple(row) in tr_set)
            ovlp = sum((ids[b] == ref_rows).float().mean(dim=-1).max().item() for b in range(64)) / 64.0
            print(
                f"{label + '_' + rname:24s} | PPL={ppl:7.2f} | D2={d2:.4f} D3={d3:.4f} | unres={unres:.3f} ||x||={r_norms.mean():.3f} | rare={rare_f:.4f} | ovlp={ovlp:.3f} exact={exact}/64",
                flush=True,
            )
            if rname == "post":
                for si in range(10 if show10 else 2):
                    print(f"  ex{si}: {texts[si][:220]!r}", flush=True)


if __name__ == "__main__":
    main()
