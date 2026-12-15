import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from cutlass_attn import cutlass_attention, cutlass_attention_jvp
from yarn import apply_yarn, rotate_yarn, yarn_cache


def silu_jvp(x: Tensor, dx: Tensor) -> tuple[Tensor, Tensor]:
    sig = torch.sigmoid(x)
    return x * sig, dx * (sig * (1.0 + x * (1.0 - sig)))


def gelu_tanh_jvp(x: Tensor, dx: Tensor) -> tuple[Tensor, Tensor]:
    k = math.sqrt(2.0 / math.pi)
    c = 0.044715
    xf = x.float()
    t = torch.tanh(k * (xf + c * xf * xf * xf))
    deriv = 0.5 * (1.0 + t) + 0.5 * xf * (1.0 - t * t) * (k * (1.0 + 3.0 * c * xf * xf))
    return F.gelu(x, approximate="tanh"), dx * deriv.to(dx.dtype)


def layernorm_jvp(
    x: Tensor,
    dx: Tensor,
    eps: float = 1e-5,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    xf = x.float()
    dxf = dx.float()
    diff = xf - xf.mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt((diff * diff).mean(dim=-1, keepdim=True) + eps)
    x_hat = diff * inv_std
    dx_hat = inv_std * (
        dxf - dxf.mean(dim=-1, keepdim=True) - x_hat * (x_hat * dxf).mean(dim=-1, keepdim=True)
    )
    if weight is not None:
        wf = weight.float()
        dx_hat = dx_hat * wf
        x_hat = x_hat * wf
    if bias is not None:
        x_hat = x_hat + bias.float()
    return x_hat.to(x.dtype), dx_hat.to(dx.dtype)


def qk_norm_jvp(x: Tensor, dx: Tensor, gain: Tensor) -> tuple[Tensor, Tensor]:
    xf = x.float()
    dxf = dx.float()
    inv_rms = (xf.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    x_hat = xf * inv_rms
    dx_hat = inv_rms * (dxf - x_hat * (x_hat * dxf).mean(dim=-1, keepdim=True))
    gf = gain.float()
    return (x_hat * gf).to(x.dtype), (dx_hat * gf).to(dx.dtype)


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

    def forward_jvp(
        self, x: Tensor, dx: Tensor, cond: Tensor, dcond: Tensor
    ) -> tuple[Tensor, Tensor]:
        b, l, h_dim = x.shape
        d_h = h_dim // self.n_heads

        sc, dsc = silu_jvp(cond, dcond)
        ada = self.adaLN(sc)
        dada = F.linear(dsc, self.adaLN.weight)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            ada.unsqueeze(1).chunk(6, dim=-1)
        )
        d_shift_msa, d_scale_msa, d_gate_msa, d_shift_mlp, d_scale_mlp, d_gate_mlp = (
            dada.unsqueeze(1).chunk(6, dim=-1)
        )

        xn1, dxn1 = layernorm_jvp(x, dx, self.norm_1.eps)
        h = xn1 * (1.0 + scale_msa) + shift_msa
        dh = dxn1 * (1.0 + scale_msa) + xn1 * d_scale_msa + d_shift_msa

        qkv = self.qkv(h).reshape(b, l, 3, self.n_heads, d_h)
        dqkv = F.linear(dh, self.qkv.weight).reshape(b, l, 3, self.n_heads, d_h)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        dq, dk, dv = dqkv[:, :, 0], dqkv[:, :, 1], dqkv[:, :, 2]
        if self.qk_norm:
            assert self.qk_gain is not None
            q, dq = qk_norm_jvp(q, dq, self.qk_gain)
            k, dk = qk_norm_jvp(k, dk, self.qk_gain)

        if l == self.og_seq_len:
            cos, sin, mscale = self.yarn_cos, self.yarn_sin, self.yarn_mscale
        else:
            cos, sin, mscale = yarn_cache(l, self.og_seq_len, d_h, device=q.device, dtype=q.dtype)
        q = rotate_yarn(q, cos, sin)
        dq = rotate_yarn(dq, cos, sin)
        k = rotate_yarn(k, cos, sin)
        dk = rotate_yarn(dk, cos, sin)

        attn_scale = (mscale ** 2) / math.sqrt(d_h)
        attn_out, d_attn_out = cutlass_attention_jvp(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dq.transpose(1, 2),
            dk.transpose(1, 2),
            dv.transpose(1, 2),
            attn_scale,
        )
        attn_out = attn_out.transpose(1, 2).reshape(b, l, h_dim)
        d_attn_out = d_attn_out.transpose(1, 2).reshape(b, l, h_dim)

        po = self.proj(attn_out)
        dpo = F.linear(d_attn_out, self.proj.weight)
        x = x + gate_msa * po
        dx = dx + d_gate_msa * po + gate_msa * dpo

        xn2, dxn2 = layernorm_jvp(x, dx, self.norm_2.eps)
        hm = xn2 * (1.0 + scale_mlp) + shift_mlp
        dhm = dxn2 * (1.0 + scale_mlp) + xn2 * d_scale_mlp + d_shift_mlp
        m1 = self.mlp_1(hm)
        dm1 = F.linear(dhm, self.mlp_1.weight)
        mg, dmg = gelu_tanh_jvp(m1, dm1)
        m2 = self.mlp_2(mg)
        dm2 = F.linear(dmg, self.mlp_2.weight)
        x = x + gate_mlp * m2
        dx = dx + d_gate_mlp * m2 + gate_mlp * dm2
        return x, dx
