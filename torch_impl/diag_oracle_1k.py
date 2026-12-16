import math
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from embeddings import l2_normalize
from eval_tinystories import distinct_n
from sample_bridge import make_split_ts
from spherical_dit import SphericalDiT


def main():
    torch.set_num_threads(16)
    device = torch.device("cpu")
    ckpt_dir = "/scratch/afrenk/sblm_torch_mem1k/ckpt"
    ckpt = torch.load(f"{ckpt_dir}/latest.pt", map_location=device, weights_only=False)
    tok = Tokenizer.from_file(f"{ckpt_dir}/tokenizer.json")
    args = ckpt["args"]
    pad_id = tok.token_to_id("<PAD>")
    seq_len = args["seq_len"]
    sigma = args["sigma"]
    emb_norm = l2_normalize(ckpt["emb_weight"].to(device))
    _, d_dim = emb_norm.shape
    inv_sqrt_d = 1.0 / math.sqrt(d_dim)

    ascii_table = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."})
    ds = load_dataset("roneneldan/TinyStories", split=f"train[:{args['dataset_size']}]")
    texts = [t.translate(ascii_table).encode("ascii", "ignore").decode("ascii") for t in ds["text"]]
    encoded = tok.encode_batch(texts)
    all_ids = torch.full((len(encoded), seq_len), pad_id, dtype=torch.long)
    for i, enc in enumerate(encoded):
        toks = enc.ids[:seq_len]
        all_ids[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
    x1_all = emb_norm[all_ids]  # [1000, 64, 128]

    model = SphericalDiT(
        emb_dim=d_dim,
        h_dim=args["hidden_dim"],
        depth=args["depth"],
        n_heads=args["n_heads"],
        seq_len=seq_len,
        qk_norm=args["qk_norm"],
    ).to(device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    def oracle_posterior(x_t, t_val):
        v_t = ((1.0 - t_val) ** 2 + (sigma ** 2) * t_val * (1.0 - t_val)) / d_dim
        dots = torch.einsum("bld,nld->bn", x_t, x1_all)
        logits = (t_val / v_t) * dots
        p_k = torch.softmax(logits, dim=-1)
        m_star = torch.einsum("bn,nld->bld", p_k, x1_all)
        return p_k, m_star

    print("=== 1. Joint Story Posterior H(K | X_t) vs Token Accuracy: Oracle vs Neural DiT (N=64 training windows) ===", flush=True)
    g = torch.Generator(device=device).manual_seed(42)
    idx = torch.arange(64)
    gt_ids = all_ids[idx]
    gt_x1 = x1_all[idx]
    x0 = torch.randn(gt_x1.shape, device=device, generator=g) * inv_sqrt_d
    eps = torch.randn(gt_x1.shape, device=device, generator=g) * inv_sqrt_d

    for t_val in [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.27, 0.35]:
        x_t = (1.0 - t_val) * x0 + t_val * gt_x1 + sigma * math.sqrt(t_val * (1.0 - t_val)) * eps
        with torch.no_grad():
            p_k, m_star = oracle_posterior(x_t, t_val)
            h_bits = float((-p_k * torch.log2(p_k.clamp_min(1e-30))).sum(dim=-1).mean())
            oracle_k_acc = float((p_k.argmax(dim=-1) == idx).float().mean())
            ora_tok_acc = float(((torch.einsum("bld,vd->blv", l2_normalize(m_star), emb_norm)).argmax(dim=-1) == gt_ids).float().mean())

            t_b = torch.full((64,), t_val, device=device)
            t_end = torch.full((64,), 0.99, device=device)
            v_dit = model(x_t, t_b, t_end)
            m_dit = x_t + (0.99 - t_val) * v_dit
            dit_tok_acc = float(((torch.einsum("bld,vd->blv", l2_normalize(m_dit), emb_norm)).argmax(dim=-1) == gt_ids).float().mean())
            cos_dit_ora = float(F.cosine_similarity(m_dit, m_star, dim=-1).mean())
            mse_dit_ora = float(((m_dit - m_star) ** 2).sum(dim=-1).mean())
            norm_ora = float(m_star.norm(dim=-1).mean())
            norm_dit = float(m_dit.norm(dim=-1).mean())
        print(
            f"t={t_val:4.2f} | H(K|Xt)={h_bits:5.2f}/9.97b (K_acc={oracle_k_acc:.3f}) | "
            f"ora_tok={ora_tok_acc:.3f} vs dit_tok={dit_tok_acc:.3f} | "
            f"cos(dit,ora)={cos_dit_ora:.3f} mse={mse_dit_ora:.3f} | ||ora||={norm_ora:.3f} ||dit||={norm_dit:.3f}",
            flush=True,
        )

    print("\n=== 2. Sampling with Exact Oracle vs DiT under Identical EndEuler_24_8 (batch=32, seed=99) ===", flush=True)
    g2_tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    if g2_tok.pad_token is None:
        g2_tok.pad_token = g2_tok.eos_token
    g2_mod = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(device).eval()

    @torch.no_grad()
    def gpt2_ppl(txt_list):
        enc = g2_tok([t for t in txt_list if t.strip()], return_tensors="pt", padding=True, truncation=True, max_length=256)
        ids, attn = enc["input_ids"], enc["attention_mask"]
        logits = g2_mod(input_ids=ids, attention_mask=attn).logits
        nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="none")
        m = attn[:, 1:].float()
        return math.exp(float((nll.view(m.shape) * m).sum()) / int(m.sum()))

    ts_24_8 = make_split_ts(24, 8, split_t=0.35)
    g_s = torch.Generator(device=device).manual_seed(99)
    x_init = torch.randn((32, seq_len, d_dim), device=device, generator=g_s) * inv_sqrt_d

    x_ora = x_init.clone()
    x_dit = x_init.clone()
    t_end = torch.full((32,), 0.99, device=device)
    with torch.no_grad():
        for i in range(ts_24_8.numel() - 1):
            s_val = float(ts_24_8[i].item())
            t_next = float(ts_24_8[i + 1].item())
            _, m_o = oracle_posterior(x_ora, s_val)
            v_o = (m_o - x_ora) / max(0.99 - s_val, 1e-2)
            x_ora = x_ora + (t_next - s_val) * v_o

            s_b = torch.full((32,), s_val, device=device)
            v_d = model(x_dit, s_b, t_end)
            if i in (0, 6, 12, 18, 24, 31):
                p_on_d, m_on_d = oracle_posterior(x_dit, s_val)
                m_pred = x_dit + (0.99 - s_val) * v_d
                h_d = float((-p_on_d * torch.log2(p_on_d.clamp_min(1e-30))).sum(dim=-1).mean())
                cos_od = float(F.cosine_similarity(m_pred, m_on_d, dim=-1).mean())
                print(
                    f"  [On DiT traj step {i:2d} t={s_val:.3f}] oracle_H(K|X_dit)={h_d:.2f}b | "
                    f"cos(dit, oracle_at_Xdit)={cos_od:.3f} | ||m_dit||={m_pred.norm(dim=-1).mean():.3f} ||m_ora||={m_on_d.norm(dim=-1).mean():.3f}",
                    flush=True,
                )
            x_dit = x_dit + (t_next - s_val) * v_d

        ids_ora = torch.einsum("bld,vd->blv", l2_normalize(x_ora), emb_norm).argmax(dim=-1)
        ids_dit = torch.einsum("bld,vd->blv", l2_normalize(x_dit), emb_norm).argmax(dim=-1)
        tr_set = set(tuple(row) for row in all_ids.tolist())
        exact_train_match_ora = sum(1 for row in ids_ora.tolist() if tuple(row) in tr_set)
        exact_train_match_dit = sum(1 for row in ids_dit.tolist() if tuple(row) in tr_set)
        mean_nn_overlap_ora = sum((ids_ora[b] == all_ids).float().mean(dim=-1).max().item() for b in range(32)) / 32.0
        mean_nn_overlap_dit = sum((ids_dit[b] == all_ids).float().mean(dim=-1).max().item() for b in range(32)) / 32.0
        texts_ora = [tok.decode(r) for r in ids_ora.tolist()]
        texts_dit = [tok.decode(r) for r in ids_dit.tolist()]
        texts_tr = [tok.decode(r) for r in all_ids[:32].tolist()]

    print(f"GT Train 32 | PPL={gpt2_ppl(texts_tr):.2f}", flush=True)
    print(f"Oracle 32   | PPL={gpt2_ppl(texts_ora):6.2f} | D2={distinct_n(texts_ora,2):.4f} | exact_mem={exact_train_match_ora}/32 | mean_nearest_train_overlap={mean_nn_overlap_ora:.3f}", flush=True)
    print(f"  ex0: {texts_ora[0][:145]!r}", flush=True)
    print(f"  ex1: {texts_ora[1][:145]!r}", flush=True)
    print(f"DiT 32      | PPL={gpt2_ppl(texts_dit):6.2f} | D2={distinct_n(texts_dit,2):.4f} | exact_mem={exact_train_match_dit}/32 | mean_nearest_train_overlap={mean_nn_overlap_dit:.3f}", flush=True)
    print(f"  ex0: {texts_dit[0][:145]!r}", flush=True)
    print(f"  ex1: {texts_dit[1][:145]!r}", flush=True)


if __name__ == "__main__":
    main()
