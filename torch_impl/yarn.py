import math
import torch
from torch import Tensor


def yarn_cache(
    seq_len: int,
    og_seq_len: int,
    d_h: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    base_periodicity: float = 10000.0,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> tuple[Tensor, Tensor, float]:
    half = d_h // 2
    scale = max(1.0, seq_len / og_seq_len)

    inv_freq = base_periodicity ** (
        -torch.arange(0, half, device=device, dtype=torch.float32) / half
    )
    wavelength = 2.0 * math.pi / inv_freq
    ratio = og_seq_len / wavelength
    ramp = torch.clamp((ratio - alpha) / (beta - alpha), 0.0, 1.0)
    yarn_freqs = (1.0 - ramp) * (inv_freq / scale) + ramp * inv_freq

    pos_vals = torch.arange(seq_len, device=device, dtype=torch.float32)
    theta = pos_vals[:, None] * yarn_freqs[None, :]  # [L, half]
    cos = torch.cos(theta).to(dtype)[:, None, :]
    sin = torch.sin(theta).to(dtype)[:, None, :]
    mscale = 0.1 * math.log(scale) + 1.0
    return cos, sin, mscale


def rotate_yarn(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    c = cos.to(dtype=x.dtype)
    s = sin.to(dtype=x.dtype)
    x_1 = x[..., :half]
    x_2 = x[..., half:]
    return torch.cat([x_1 * c - x_2 * s, x_1 * s + x_2 * c], dim=-1)


def apply_yarn(
    q: Tensor,
    k: Tensor,
    og_seq_len: int,
    base_periodicity: float = 10000.0,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> tuple[Tensor, Tensor, float]:
    l = q.shape[-3]
    d_h = q.shape[-1]
    cos, sin, mscale = yarn_cache(
        l,
        og_seq_len,
        d_h,
        device=q.device,
        dtype=q.dtype,
        base_periodicity=base_periodicity,
        alpha=alpha,
        beta=beta,
    )
    return rotate_yarn(q, cos, sin), rotate_yarn(k, cos, sin), mscale

