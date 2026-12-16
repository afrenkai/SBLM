import math
import torch
from torch import Tensor

from embeddings import l2_normalize
from spherical_dit import SphericalDiT


@torch.no_grad()
def _vfm_velocity(
    model: SphericalDiT, emb_norm: Tensor, x_curr: Tensor, s: Tensor, t: Tensor
) -> Tensor:
    raw = model(x_curr, s, t)
    one_minus_s = (1.0 - s[:, None, None]).clamp_min(1e-2)
    x1_dir = l2_normalize(x_curr + one_minus_s * raw)
    probs = torch.softmax(torch.einsum("bld,vd->blv", x1_dir, emb_norm) / 0.1, dim=-1)
    x1_hat = torch.einsum("blv,vd->bld", probs.to(emb_norm.dtype), emb_norm)
    return (x1_hat - x_curr) / one_minus_s


def make_split_ts(
    n_early: int = 24,
    n_late: int = 8,
    split_t: float = 0.35,
    t_min: float = 1e-2,
    t_max: float = 1.0 - 1e-2,
) -> Tensor:
    early = torch.linspace(t_min, split_t, n_early + 1)
    late = torch.linspace(split_t, t_max, n_late + 1)[1:]
    return torch.cat([early, late])


def decode_states(
    x_curr: Tensor,
    emb_norm: Tensor,
    log_prior: Tensor | None = None,
    prior_tau: float = 0.10,
    prior_thresh: float = 0.98,
    prior_width: float = 0.10,
) -> Tensor:
    x_sphere = l2_normalize(x_curr)
    cos = torch.einsum("bld,vd->blv", x_sphere, emb_norm)
    if log_prior is None:
        return torch.argmax(cos, dim=-1)
    r = torch.linalg.vector_norm(x_curr, dim=-1, keepdim=True)
    w = torch.clamp((prior_thresh - r) / prior_width, 0.0, 1.0)
    logits = cos / prior_tau + w * log_prior.to(device=cos.device, dtype=cos.dtype)[None, None, :]
    return torch.argmax(logits, dim=-1)


@torch.no_grad()
def _predict_endpoint(
    model: SphericalDiT,
    emb_norm: Tensor,
    x_curr: Tensor,
    s: Tensor,
    t_eval: Tensor,
    endpoint_mode: str = "none",
    vfm: bool = False,
) -> Tensor:
    one_minus_s = (1.0 - s[:, None, None]).clamp_min(1e-2)
    if endpoint_mode == "cat-posterior":
        logits = model.forward_logits(x_curr, s, s)
        probs = torch.softmax(logits.float(), dim=-1)
        return torch.einsum("blv,vd->bld", probs.to(emb_norm.dtype), emb_norm)
    if endpoint_mode == "end-mse":
        return x_curr + one_minus_s * model(x_curr, s, s)
    if vfm:
        x1_dir = l2_normalize(x_curr + one_minus_s * model(x_curr, s, t_eval))
        probs = torch.softmax(torch.einsum("bld,vd->blv", x1_dir, emb_norm) / 0.1, dim=-1)
        return torch.einsum("blv,vd->bld", probs.to(emb_norm.dtype), emb_norm)
    return x_curr + (t_eval[:, None, None] - s[:, None, None]).clamp_min(1e-2) * model(x_curr, s, t_eval)


def _endpoint_to_drift(
    x_curr: Tensor,
    m_pred: Tensor,
    s_val: float,
    sigma: float,
    drift_mode: str,
) -> Tensor:
    if drift_mode == "pf-ode":
        num = -(1.0 - s_val) + 0.5 * (sigma ** 2) * (1.0 - 2.0 * s_val)
        den = max((1.0 - s_val) ** 2 + (sigma ** 2) * s_val * (1.0 - s_val), 1e-6)
        return m_pred + (num / den) * (x_curr - s_val * m_pred)
    return (m_pred - x_curr) / max(1.0 - s_val, 1e-2)


def _ancestral_step(
    x_curr: Tensor,
    m_pred: Tensor,
    s_val: float,
    t_val: float,
    sigma: float,
    d_dim: int,
    add_noise: bool,
    generator: torch.Generator | None,
) -> Tensor:
    """Approximate Gaussian ancestral reverse step consistent with marginal N(t*e, v_t*I)."""
    vs = ((1.0 - s_val) ** 2 + (sigma ** 2) * s_val * (1.0 - s_val)) / d_dim
    vt = ((1.0 - t_val) ** 2 + (sigma ** 2) * t_val * (1.0 - t_val)) / d_dim
    c = (s_val / t_val) * (vt / max(vs, 1e-12)) if t_val > 0.0 else 0.0
    var = max(vt - ((s_val / t_val) ** 2) * (vt ** 2) / max(vs, 1e-12), 0.0) if (add_noise and t_val > 0.0) else 0.0
    x_next = t_val * m_pred + c * (x_curr - s_val * m_pred)
    if var > 0.0:
        x_next = x_next + math.sqrt(var) * torch.randn(x_curr.shape, device=x_curr.device, generator=generator)
    return x_next


@torch.no_grad()
def integrate_bridge(
    model: SphericalDiT,
    emb_weight: Tensor,
    x_init: Tensor,
    ts: Tensor,
    sigma: float = 0.05,
    stochastic: bool = False,
    generator: torch.Generator | None = None,
    vfm: bool = False,
    diag_ode: bool = False,
    noise_scale_mult: float = 1.0,
    t_eval_mode: str = "auto",
    endpoint_mode: str = "none",
    drift_mode: str = "auto",
    sde_mode: str = "cond-bridge",
) -> Tensor:
    model.eval()
    device = emb_weight.device
    batch_size = x_init.shape[0]
    d_dim = emb_weight.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(d_dim)
    emb_norm = l2_normalize(emb_weight)
    x_curr = x_init.to(device)
    grid = ts.to(device)
    t_end = torch.full((batch_size,), 1.0 - 1e-2, device=device)
    steps = grid.numel() - 1

    for i in range(steps):
        s_val = float(grid[i].item())
        t_val = float(grid[i + 1].item())
        dt = t_val - s_val
        s = torch.full((batch_size,), s_val, device=device)
        t = torch.full((batch_size,), t_val, device=device)
        if t_eval_mode == "end":
            t_eval = t_end
        elif t_eval_mode == "diag":
            t_eval = s
        elif t_eval_mode == "next":
            t_eval = t
        else:
            t_eval = s if (diag_ode or endpoint_mode != "none") else (t_end if stochastic else t)

        if sde_mode == "ancestral":
            m_pred = _predict_endpoint(model, emb_norm, x_curr, s, t_eval, endpoint_mode=endpoint_mode, vfm=vfm)
            x_next = _ancestral_step(x_curr, m_pred, s_val, t_val, sigma, d_dim, stochastic and i < steps - 1, generator)
        else:
            if endpoint_mode != "none" or drift_mode in ("pf-ode", "end-euler", "bridge-sde"):
                m_pred = _predict_endpoint(model, emb_norm, x_curr, s, t_eval, endpoint_mode=endpoint_mode, vfm=vfm)
                v_step = _endpoint_to_drift(x_curr, m_pred, s_val, sigma, drift_mode)
            elif vfm:
                v_step = _vfm_velocity(model, emb_norm, x_curr, s, t_eval)
            else:
                v_step = model(x_curr, s, t_eval)

            x_next = x_curr + dt * v_step
            if stochastic and i < steps - 1 and noise_scale_mult > 0.0:
                if sde_mode == "euler-maruyama":
                    diff_var = max(dt, 0.0)
                else:
                    diff_var = max(dt * (1.0 - t_val) / (1.0 - s_val), 0.0)
                noise_scale = (noise_scale_mult * sigma * inv_sqrt_d) * math.sqrt(diff_var)
                x_next = x_next + noise_scale * torch.randn(
                    x_curr.shape, device=device, generator=generator
                )

        x_curr = x_next
    return x_curr


@torch.no_grad()
def sample_bridge(
    model: SphericalDiT,
    emb_weight: Tensor,
    batch_size: int = 4,
    seq_len: int = 32,
    n_steps: int = 8,
    sigma: float = 0.05,
    stochastic: bool = False,
    generator: torch.Generator | None = None,
    vfm: bool = False,
    diag_ode: bool = False,
    noise_scale_mult: float = 1.0,
    ts: Tensor | None = None,
    t_eval_mode: str = "auto",
    endpoint_mode: str = "none",
    drift_mode: str = "auto",
    sde_mode: str = "cond-bridge",
    decode_mode: str = "cosine",
    log_prior: Tensor | None = None,
    prior_tau: float = 0.10,
    prior_thresh: float = 0.98,
    prior_width: float = 0.10,
    return_states: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    device = emb_weight.device
    d_dim = emb_weight.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(d_dim)
    emb_norm = l2_normalize(emb_weight)

    x_init = torch.randn((batch_size, seq_len, d_dim), device=device, generator=generator) * inv_sqrt_d
    grid = torch.linspace(1e-2, 1.0 - 1e-2, n_steps + 1, device=device) if ts is None else ts.to(device)
    x_curr = integrate_bridge(
        model,
        emb_weight,
        x_init,
        grid,
        sigma=sigma,
        stochastic=stochastic,
        generator=generator,
        vfm=vfm,
        diag_ode=diag_ode,
        noise_scale_mult=noise_scale_mult,
        t_eval_mode=t_eval_mode,
        endpoint_mode=endpoint_mode,
        drift_mode=drift_mode,
        sde_mode=sde_mode,
    )

    if decode_mode == "posterior":
        t_end = torch.full((batch_size,), float(grid[-1].item()), device=device)
        ids = torch.argmax(model.forward_logits(x_curr, t_end, t_end), dim=-1)
    else:
        if vfm:
            t_end = torch.full((batch_size,), 1.0 - 1e-2, device=device)
            x_decode = l2_normalize(x_curr + 1e-2 * model(x_curr, t_end, t_end))
        else:
            x_decode = x_curr
        ids = decode_states(
            x_decode,
            emb_norm,
            log_prior=log_prior,
            prior_tau=prior_tau,
            prior_thresh=prior_thresh,
            prior_width=prior_width,
        )
    return (ids, x_curr) if return_states else ids


@torch.no_grad()
def repair_pass(
    model: SphericalDiT,
    emb_weight: Tensor,
    ids: Tensor,
    t_rep: float = 0.30,
    n_steps: int = 14,
    sigma: float = 0.05,
    generator: torch.Generator | None = None,
    log_prior: Tensor | None = None,
    prior_tau: float = 0.10,
    prior_thresh: float = 0.98,
    prior_width: float = 0.10,
    t_eval_mode: str = "end",
) -> tuple[Tensor, Tensor]:
    """One continuous bridge re-corruption + EndEuler repair pass from discrete `ids`."""
    device = emb_weight.device
    emb_norm = l2_normalize(emb_weight)
    x1 = emb_norm[ids.to(device)]
    inv_sqrt_d = 1.0 / math.sqrt(emb_norm.shape[-1])
    x0 = torch.randn(x1.shape, device=device, generator=generator) * inv_sqrt_d
    eps = torch.randn(x1.shape, device=device, generator=generator) * inv_sqrt_d
    x_corr = (1.0 - t_rep) * x0 + t_rep * x1 + sigma * math.sqrt(t_rep * (1.0 - t_rep)) * eps
    if t_rep < 0.35:
        n_e = max(4, round(n_steps * 0.5))
        grid = make_split_ts(n_early=n_e, n_late=max(n_steps - n_e, 4), split_t=0.35, t_min=t_rep)
    else:
        grid = torch.linspace(t_rep, 1.0 - 1e-2, n_steps + 1, device=device)
    x_fin = integrate_bridge(
        model,
        emb_weight,
        x_corr,
        grid,
        sigma=sigma,
        stochastic=False,
        generator=generator,
        t_eval_mode=t_eval_mode,
    )
    out_ids = decode_states(
        x_fin,
        emb_norm,
        log_prior=log_prior,
        prior_tau=prior_tau,
        prior_thresh=prior_thresh,
        prior_width=prior_width,
    )
    return out_ids, x_fin
