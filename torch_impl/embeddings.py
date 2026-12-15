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
