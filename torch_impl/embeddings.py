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
