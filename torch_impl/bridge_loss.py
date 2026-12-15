import math
import torch
import torch.nn.functional as F
from torch import Tensor

from embeddings import l2_normalize, sample_logit_normal
from spherical_dit import SphericalDiT


def loss_core(
    model: SphericalDiT,
    emb_weight: Tensor,
    token_ids: Tensor,
    x0_d: Tensor,
    t_d: Tensor,
    eps_d: Tensor,
    x0_o: Tensor,
    s_o: Tensor,
    t_o: Tensor,
    eps_o: Tensor,
    *,
    sigma: float = 0.05,
    ce_weight: float = 0.5,
    unif_weight: float = 0.3,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    emb_norm = l2_normalize(emb_weight)  # [V, D] on S^(D-1)
    v_size, _ = emb_norm.shape
    b_size, _ = token_ids.shape
    b_diag = t_d.shape[0]
    b_off = s_o.shape[0]
    device = token_ids.device

    x1 = emb_norm[token_ids].detach()
    x1_d, tok_d = x1[:b_diag], token_ids[:b_diag]
    t_v = t_d[:, None, None]

    x_t = (1.0 - t_v) * x0_d + t_v * x1_d + sigma * torch.sqrt(t_v * (1.0 - t_v)) * eps_d
    u_t = (x1_d - x0_d) + ((1.0 - 2.0 * t_v) / (2.0 * torch.sqrt(t_v * (1.0 - t_v)))) * sigma * eps_d

    v_diag = model(x_t, t_d, t_d)
    loss_diag = torch.mean(torch.sum((v_diag - u_t) ** 2, dim=-1))

    x1_hat = l2_normalize(x_t + (1.0 - t_v) * v_diag)
    logits_d = torch.einsum("bld,vd->blv", x1_hat, emb_norm) / 0.1
    ce_per_tok = F.cross_entropy(logits_d.reshape(-1, v_size), tok_d.reshape(-1), reduction="none")
    loss_ce = torch.mean((t_d ** 2) * ce_per_tok.reshape(b_diag, -1).mean(dim=-1))

    x1_o = x1[b_diag:]
    s_v, t_v_o = s_o[:, None, None], t_o[:, None, None]
    x_s = (1.0 - s_v) * x0_o + s_v * x1_o + sigma * torch.sqrt(s_v * (1.0 - s_v)) * eps_o

    # Official Genentech slim-lsd (stopgrad_type='simp'): live `model` in JVP (no EMA delay),
    # stopgrad on dv_dt and target v_tt, plus adaptive flowmap weighting (p=0.75, eps=1e-3).
    def fn_t(t_in: Tensor) -> Tensor:
        return model(x_s, s_o, t_in)

    v_st, dv_dt = torch.func.jvp(fn_t, (t_o,), (torch.ones_like(t_o),))
    left = v_st + (t_v_o - s_v) * dv_dt.detach()
    with torch.no_grad():
        X_st = x_s + (t_v_o - s_v) * v_st.detach()
        right = model(X_st, t_o, t_o).detach()
    sq_slim = torch.sum((left - right) ** 2, dim=-1)
    adp_wt = (sq_slim.detach() + 1e-3).pow(0.75)
    loss_slim = torch.mean(sq_slim / adp_wt)

    sim = emb_norm @ emb_norm.T
    eye = torch.eye(v_size, device=device, dtype=emb_norm.dtype)
    logits_unif = 4.0 * sim - 1e9 * eye
    loss_unif = torch.logsumexp(logits_unif.reshape(-1), dim=0) - math.log(v_size * (v_size - 1))

    w_diag, w_slim = b_diag / b_size, b_off / b_size
    total_loss = (
        w_diag * loss_diag
        + w_slim * loss_slim
        + ce_weight * loss_ce
        + unif_weight * loss_unif
    )
    return total_loss, (
        loss_diag.detach(),
        loss_slim.detach(),
        loss_ce.detach(),
        loss_unif.detach(),
    )


def loss_fn(
    model: SphericalDiT,
    ema_model: SphericalDiT,
    emb_weight: Tensor,         # [V, D]
    token_ids: Tensor,          # [B, L]
    sigma: float = 0.05,
    diag_frac: float = 0.875,
    eps_t: float = 1e-2,
    logit_std: float = 1.0,
    ce_weight: float = 0.5,
    unif_weight: float = 0.3,
    generator: torch.Generator | None = None,
    noise_overrides: dict[str, Tensor] | None = None,
    core_fn=None,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    del ema_model
    d_dim = emb_weight.shape[-1]
    b_size, seq_len = token_ids.shape
    b_diag = int(b_size * diag_frac)
    b_off = b_size - b_diag
    inv_sqrt_d = 1.0 / math.sqrt(d_dim)
    device = token_ids.device

    if noise_overrides is not None:
        x0_d, t_d, eps_d = noise_overrides["x0_d"], noise_overrides["t_d"], noise_overrides["eps_d"]
        x0_o, s_o, t_o, eps_o = (
            noise_overrides["x0_o"],
            noise_overrides["s_o"],
            noise_overrides["t_o"],
            noise_overrides["eps_o"],
        )
    else:
        x0_d = torch.randn((b_diag, seq_len, d_dim), device=device, generator=generator) * inv_sqrt_d
        t_d = sample_logit_normal((b_diag,), device=device, std=logit_std, eps_t=eps_t, generator=generator)
        eps_d = torch.randn((b_diag, seq_len, d_dim), device=device, generator=generator) * inv_sqrt_d
        x0_o = torch.randn((b_off, seq_len, d_dim), device=device, generator=generator) * inv_sqrt_d
        u1 = sample_logit_normal((b_off,), device=device, std=logit_std, eps_t=eps_t, generator=generator)
        u2 = sample_logit_normal((b_off,), device=device, std=logit_std, eps_t=eps_t, generator=generator)
        s_o, t_o = torch.minimum(u1, u2), torch.maximum(u1, u2)
        eps_o = torch.randn((b_off, seq_len, d_dim), device=device, generator=generator) * inv_sqrt_d

    fn = loss_core if core_fn is None else core_fn
    return fn(
        model,
        emb_weight,
        token_ids,
        x0_d,
        t_d,
        eps_d,
        x0_o,
        s_o,
        t_o,
        eps_o,
        sigma=sigma,
        ce_weight=ce_weight,
        unif_weight=unif_weight,
    )
