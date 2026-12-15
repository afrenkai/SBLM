import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from cutlass_attn import cutlass_attention
from yarn import apply_yarn, rotate_yarn, yarn_cache


class DiTBlock(nn.Module):
    def __init__(self, h_dim: int, n_heads: int, og_seq_len: int, qk_norm: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.og_seq_len = og_seq_len
        self.qk_norm = qk_norm
        d_h = h_dim // n_heads
        self.norm_1 = nn.LayerNorm(h_dim, elementwise_affine=False)
        self.norm_2 = nn.LayerNorm(h_dim, elementwise_affine=False)
        self.qkv = nn.Linear(h_dim, h_dim * 3)
        self.proj = nn.Linear(h_dim, h_dim)
        self.mlp_1 = nn.Linear(h_dim, h_dim * 4)
        self.mlp_2 = nn.Linear(h_dim * 4, h_dim)
        self.qk_gain = nn.Parameter(torch.ones(d_h)) if qk_norm else None

        self.adaLN = nn.Linear(h_dim, h_dim * 6)
        nn.init.zeros_(self.adaLN.weight)
        nn.init.zeros_(self.adaLN.bias)
        cos, sin, mscale = yarn_cache(og_seq_len, og_seq_len, d_h)
        self.register_buffer("yarn_cos", cos, persistent=False)
        self.register_buffer("yarn_sin", sin, persistent=False)
        self.yarn_mscale = mscale

    def _apply_qk_norm(self, x: Tensor) -> Tensor:
        assert self.qk_gain is not None
        xf = x.float()
        inv_rms = (xf.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
        return (xf * inv_rms * self.qk_gain).to(x.dtype)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        b, l, h_dim = x.shape
        d_h = h_dim // self.n_heads

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN(F.silu(cond)).unsqueeze(1).chunk(6, dim=-1)
        )

        h = self.norm_1(x) * (1.0 + scale_msa) + shift_msa
        qkv = self.qkv(h).reshape(b, l, 3, self.n_heads, d_h)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if self.qk_norm:
            q = self._apply_qk_norm(q)
            k = self._apply_qk_norm(k)
        if l == self.og_seq_len:
            q = rotate_yarn(q, self.yarn_cos, self.yarn_sin)
            k = rotate_yarn(k, self.yarn_cos, self.yarn_sin)
            mscale = self.yarn_mscale
        else:
            q, k, mscale = apply_yarn(q, k, self.og_seq_len)

        attn_scale = (mscale ** 2) / math.sqrt(d_h)
        attn_out = cutlass_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_scale
        )
        attn_out = attn_out.transpose(1, 2).reshape(b, l, h_dim)
        x = x + gate_msa * self.proj(attn_out)

        h = self.norm_2(x) * (1.0 + scale_mlp) + shift_mlp
        h = self.mlp_2(F.gelu(self.mlp_1(h), approximate="tanh"))
        x = x + gate_mlp * h
        return x
