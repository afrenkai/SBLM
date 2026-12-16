import math
import torch
import torch.nn.functional as F
from torch import Tensor

from embeddings import l2_normalize, l2_normalize_with_jvp, sample_ctx_mix_time, sample_logit_normal
from spherical_dit import SphericalDiT


def _softmax_with_jvp(logits: Tensor, dlogits: Tensor) -> tuple[Tensor, Tensor]:
    probs = torch.softmax(logits.float(), dim=-1)
    dl = dlogits.float()
    dprobs = probs * (dl - torch.sum(probs * dl, dim=-1, keepdim=True))
    return probs.to(logits.dtype), dprobs.to(logits.dtype)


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
    ce_time_pow: float = 2.0,
    vfm: bool = False,
    endpoint_mode: str = "none",
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    emb_norm = l2_normalize(emb_weight)  # [V, D] on S^(D-1)
    v_size, d_size = emb_norm.shape
    b_size, l = token_ids.shape
    b_diag = t_d.shape[0]
    b_off = s_o.shape[0]
    device = token_ids.device

    x1 = emb_norm[token_ids].detach()
    x1_d, tok_d = x1[:b_diag], token_ids[:b_diag]
    t_v = t_d[:, None, None]

    x_t = (1.0 - t_v) * x0_d + t_v * x1_d + sigma * torch.sqrt(t_v * (1.0 - t_v)) * eps_d
    u_t = (x1_d - x0_d) + ((1.0 - 2.0 * t_v) / (2.0 * torch.sqrt(t_v * (1.0 - t_v)))) * sigma * eps_d

    if vfm:
        raw_d = model(x_t, t_d, t_d)
        x1_dir_d = l2_normalize(x_t + (1.0 - t_v) * raw_d)
        logits_d = torch.einsum("bld,vd->blv", x1_dir_d, emb_norm) / 0.1
        loss_diag = F.cross_entropy(logits_d.reshape(-1, v_size), tok_d.reshape(-1))
        loss_ce = loss_diag.detach()

        x1_o = x1[b_diag:]
        s_v, t_v_o = s_o[:, None, None], t_o[:, None, None]
        x_s = (1.0 - s_v) * x0_o + s_v * x1_o + sigma * torch.sqrt(s_v * (1.0 - s_v)) * eps_o

        emb_det = emb_norm.detach()
        raw_st, draw_st_dt = model.forward_jvp(x_s, s_o, t_o)
        one_minus_s = (1.0 - s_v).clamp_min(1e-2)
        dir_st, ddir_st_dt = l2_normalize_with_jvp(
            x_s + one_minus_s * raw_st, one_minus_s * draw_st_dt
        )
        logits_st = torch.einsum("bld,vd->blv", dir_st, emb_det) / 0.1
        dlogits_st = torch.einsum("bld,vd->blv", ddir_st_dt, emb_det) / 0.1
        probs_st, dprobs_st = _softmax_with_jvp(logits_st, dlogits_st)
        x1_hat_st = torch.einsum("blv,vd->bld", probs_st.to(emb_det.dtype), emb_det)
        dx1_hat_st = torch.einsum("blv,vd->bld", dprobs_st.to(emb_det.dtype), emb_det)
        v_st = (x1_hat_st - x_s) / one_minus_s
        dv_dt = dx1_hat_st / one_minus_s

        left_scaled = (1.0 - t_v_o) * (v_st + (t_v_o - s_v) * dv_dt.detach())
        with torch.no_grad():
            X_st = x_s + (t_v_o - s_v) * v_st.detach()
            raw_tt = model(X_st, t_o, t_o)
            one_minus_t = (1.0 - t_v_o).clamp_min(1e-2)
            dir_tt = l2_normalize(X_st + one_minus_t * raw_tt)
            probs_tt = torch.softmax(torch.einsum("bld,vd->blv", dir_tt, emb_det) / 0.1, dim=-1)
            x1_hat_tt = torch.einsum("blv,vd->bld", probs_tt.to(emb_det.dtype), emb_det)
            right_scaled = (x1_hat_tt - X_st).detach()
        sq_slim = torch.sum((left_scaled - right_scaled) ** 2, dim=-1)
        adp_wt = (sq_slim.detach() + 1e-3).pow(0.75)
        loss_slim = torch.mean(sq_slim / adp_wt)
    elif endpoint_mode == "end-mse":
        v_diag = model(x_t, t_d, t_d)
        m_pred = x_t + (1.0 - t_v) * v_diag
        loss_diag = torch.mean(torch.sum((m_pred - x1_d) ** 2, dim=-1))
        loss_ce = torch.zeros((), device=device, dtype=loss_diag.dtype)
        loss_slim = torch.zeros((), device=device, dtype=loss_diag.dtype)
    elif endpoint_mode == "cat-posterior":
        logits_d = model.forward_logits(x_t, t_d, t_d)
        ce_per_tok = F.cross_entropy(logits_d.reshape(-1, v_size), tok_d.reshape(-1), reduction="none")
        ce_per_ex = ce_per_tok.reshape(b_diag, -1).mean(dim=-1)
        loss_ce = torch.mean((t_d ** ce_time_pow) * ce_per_ex) if ce_time_pow != 0.0 else torch.mean(ce_per_ex)
        loss_diag = torch.zeros((), device=device, dtype=loss_ce.dtype)
        loss_slim = torch.zeros((), device=device, dtype=loss_ce.dtype)
    else:
        #TODO: revisit NFE-1
        v_diag = model(x_t, t_d, t_d)
        loss_diag = torch.mean(torch.sum((v_diag - u_t) ** 2, dim=-1))

        x1_hat = l2_normalize(x_t + (1.0 - t_v) * v_diag)
        logits_d = torch.einsum("bld,vd->blv", x1_hat, emb_norm) / 0.1
        ce_per_tok = F.cross_entropy(logits_d.reshape(-1, v_size), tok_d.reshape(-1), reduction="none")
        ce_per_ex = ce_per_tok.reshape(b_diag, -1).mean(dim=-1)
        loss_ce = torch.mean((t_d ** ce_time_pow) * ce_per_ex) if ce_time_pow != 0.0 else torch.mean(ce_per_ex)

        x1_o = x1[b_diag:]
        s_v, t_v_o = s_o[:, None, None], t_o[:, None, None]
        x_s = (1.0 - s_v) * x0_o + s_v * x1_o + sigma * torch.sqrt(s_v * (1.0 - s_v)) * eps_o

        # Official Genentech slim-lsd (stopgrad_type='simp'): live `model` in JVP (no EMA delay),
        # stopgrad on dv_dt and target v_tt, plus adaptive flowmap weighting (p=0.75, eps=1e-3).
        v_st, dv_dt = model.forward_jvp(x_s, s_o, t_o)
        left = v_st + (t_v_o - s_v) * dv_dt.detach()
        with torch.no_grad():
            X_st = x_s + (t_v_o - s_v) * v_st.detach()
            right = model(X_st, t_o, t_o).detach()
        sq_slim = torch.sum((left - right) ** 2, dim=-1)
        adp_wt = (sq_slim.detach() + 1e-3).pow(0.75)
        loss_slim = torch.mean(sq_slim / adp_wt)

    # TODO: fuse or approx in some way, since getting cov mat not tractable
    sim = emb_norm @ emb_norm.T
    eye = torch.eye(v_size, device=device, dtype=emb_norm.dtype)
    # this is from simclr/infonce, if you do logsumexp with tau 0.25, you get 4 (1/0.25 = 4)
    logits_unif = 4.0 * sim - 1e9 * eye
    loss_unif = torch.logsumexp(logits_unif.reshape(-1), dim=0) - math.log(v_size * (v_size - 1))

    w_diag, w_slim = b_diag / b_size, b_off / b_size
    if endpoint_mode == "end-mse":
        total_loss = loss_diag + unif_weight * loss_unif
    elif endpoint_mode == "cat-posterior":
        total_loss = loss_ce + unif_weight * loss_unif
    else:
        total_loss = w_diag * loss_diag + w_slim * loss_slim + unif_weight * loss_unif
        if not vfm:
            total_loss = total_loss + ce_weight * loss_ce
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
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    ce_weight: float = 0.5,
    unif_weight: float = 0.3,
    ce_time_pow: float = 2.0,
    generator: torch.Generator | None = None,
    noise_overrides: dict[str, Tensor] | None = None,
    core_fn=None,
    vfm: bool = False,
    endpoint_mode: str = "none",
    time_schedule: str = "logit-normal",
    ctx_mix_prob: float = 0.65,
    ctx_low: float = 0.10,
    ctx_high: float = 0.27,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.05,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    del ema_model
    d_dim = emb_weight.shape[-1]
    b_size, seq_len = token_ids.shape
    b_diag = b_size if endpoint_mode != "none" else int(b_size * diag_frac)
    b_off = b_size - b_diag
    inv_sqrt_d = 1.0 / math.sqrt(d_dim)
    device = token_ids.device

    def _sample_t(n: int) -> Tensor:
        if time_schedule == "ctx-mix":
            return sample_ctx_mix_time(
                (n,),
                device=device,
                ctx_prob=ctx_mix_prob,
                ctx_low=ctx_low,
                ctx_high=ctx_high,
                low_prob=low_t_prob,
                low_max=low_t_max,
                mean=logit_mean,
                std=logit_std,
                eps_t=eps_t,
                generator=generator,
            )
        return sample_logit_normal(
            (n,), device=device, mean=logit_mean, std=logit_std, eps_t=eps_t, generator=generator
        )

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
        t_d = _sample_t(b_diag)
        eps_d = torch.randn((b_diag, seq_len, d_dim), device=device, generator=generator) * inv_sqrt_d
        x0_o = torch.randn((b_off, seq_len, d_dim), device=device, generator=generator) * inv_sqrt_d
        u1 = _sample_t(b_off)
        u2 = _sample_t(b_off)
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
        ce_time_pow=ce_time_pow,
        vfm=vfm,
        endpoint_mode=endpoint_mode,
    )
