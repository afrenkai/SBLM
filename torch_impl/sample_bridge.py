import math
import torch
from torch import Tensor

from embeddings import l2_normalize
from spherical_dit import SphericalDiT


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
) -> Tensor:
    model.eval()
    device = emb_weight.device
    d_dim = emb_weight.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(d_dim)

    x_curr = torch.randn((batch_size, seq_len, d_dim), device=device, generator=generator) * inv_sqrt_d
    ts = torch.linspace(1e-2, 1.0 - 1e-2, n_steps + 1, device=device)
    t_end = torch.full((batch_size,), 1.0 - 1e-2, device=device)

    for i in range(n_steps):
        s = torch.full((batch_size,), ts[i].item(), device=device)
        t = torch.full((batch_size,), ts[i + 1].item(), device=device)

        if stochastic:
            v_s1 = model(x_curr, s, t_end)
            x_next = x_curr + (ts[i + 1] - ts[i]) * v_s1
            if i < n_steps - 1:
                noise_scale = (sigma * inv_sqrt_d) * math.sqrt(
                    max(((ts[i + 1] - ts[i]) * (1.0 - ts[i + 1]) / (1.0 - ts[i])).item(), 0.0)
                )
                x_next = x_next + noise_scale * torch.randn(
                    x_curr.shape, device=device, generator=generator
                )
        else:
            v_st = model(x_curr, s, t)
            x_next = x_curr + (ts[i + 1] - ts[i]) * v_st

        x_curr = x_next

    x_sphere = l2_normalize(x_curr)
    emb_norm = l2_normalize(emb_weight)
    logits = torch.einsum("bld,vd->blv", x_sphere, emb_norm)
    return torch.argmax(logits, dim=-1)
