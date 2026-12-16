import math
import torch
import torch.nn.functional as F
from diffusers.models.embeddings import get_timestep_embedding
from torch import Tensor


def sinusoidal_emb(t: Tensor, dim: int, scale: float = 2.0 * math.pi) -> Tensor:
    return get_timestep_embedding(
        timesteps=t,
        embedding_dim=dim,
        flip_sin_to_cos=True,
        downscale_freq_shift=0.0,
        scale=scale,
    )


def sinusoidal_emb_with_jvp(
    t: Tensor, dim: int, scale: float = 2.0 * math.pi
) -> tuple[Tensor, Tensor]:
    """Return `(emb(t), d/dt emb(t))` matching `sinusoidal_emb` for compiled JVP without fwAD."""
    half = dim // 2
    exponent = (-math.log(10000.0) / half) * torch.arange(
        half, device=t.device, dtype=torch.float32
    )
    freqs = scale * torch.exp(exponent)
    args = t[:, None].float() * freqs[None, :]
    c = torch.cos(args)
    s = torch.sin(args)
    emb = torch.cat([c, s], dim=-1)
    d_emb = torch.cat([-s * freqs[None, :], c * freqs[None, :]], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
        d_emb = F.pad(d_emb, (0, 1, 0, 0))
    return emb, d_emb


def l2_normalize(x: Tensor, eps: float = 1e-6) -> Tensor:
    return F.normalize(x, p=2.0, dim=-1, eps=eps)


def l2_normalize_with_jvp(x: Tensor, dx: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Differentiable `(l2_normalize(x), d/dt l2_normalize(x))` for compiled VFM JVP."""
    xf = x.float()
    dxf = dx.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp_min(eps)
    inv_norm = 1.0 / norm
    x_hat = xf * inv_norm
    dx_hat = inv_norm * (dxf - x_hat * torch.sum(x_hat * dxf, dim=-1, keepdim=True))
    return x_hat.to(x.dtype), dx_hat.to(dx.dtype)


def sample_logit_normal(
    shape: tuple[int, ...],
    device: torch.device,
    mean: float = 0.0,
    std: float = 1.0,
    eps_t: float = 1e-2,
    generator: torch.Generator | None = None,
) -> Tensor:
    z = torch.randn(shape, device=device, generator=generator)
    t = torch.sigmoid(mean + std * z)
    return torch.clamp(t, eps_t, 1.0 - eps_t)


def sample_ctx_mix_time(
    shape: tuple[int, ...],
    device: torch.device,
    ctx_prob: float = 0.65,
    ctx_low: float = 0.05,
    ctx_high: float = 0.30,
    low_prob: float = 0.0,
    low_max: float = 0.05,
    mean: float = 0.0,
    std: float = 1.0,
    eps_t: float = 1e-2,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample from `low_prob * U(eps_t, low_max) + ctx_prob * U(ctx_low, ctx_high) + rest * LogitNormal(mean, std)`."""
    u = torch.rand(shape, device=device, generator=generator)
    t_low = eps_t + max(low_max - eps_t, 0.0) * torch.rand(shape, device=device, generator=generator)
    t_ctx = ctx_low + (ctx_high - ctx_low) * torch.rand(shape, device=device, generator=generator)
    t_base = sample_logit_normal(
        shape, device=device, mean=mean, std=std, eps_t=eps_t, generator=generator
    )
    out = torch.where(u < low_prob, t_low, torch.where(u < (low_prob + ctx_prob), t_ctx, t_base))
    return torch.clamp(out, eps_t, 1.0 - eps_t)
