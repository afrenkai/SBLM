import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from dit_block import DiTBlock, layernorm_jvp, silu_jvp
from embeddings import sinusoidal_emb, sinusoidal_emb_with_jvp


class SphericalDiT(nn.Module):
    def __init__(
        self,
        emb_dim: int = 16,
        h_dim: int = 256,
        depth: int = 6,
        n_heads: int = 4,
        seq_len: int = 128,
        qk_norm: bool = False,
        vocab_size: int = 0,
    ):
        super().__init__()
        self.hidden_dim = h_dim
        self.in_proj = nn.Linear(emb_dim, h_dim)
        # Matches eqx.nn.MLP(..., depth=2, activation=silu): 3 Linear layers
        self.time_mlp = nn.Sequential(
            nn.Linear(h_dim * 2, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, h_dim),
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(h_dim=h_dim, n_heads=n_heads, og_seq_len=seq_len, qk_norm=qk_norm)
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(h_dim)
        self.out_proj = nn.Linear(h_dim, emb_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.vocab_head = nn.Linear(h_dim, vocab_size) if vocab_size > 0 else None
        if self.vocab_head is not None:
            nn.init.zeros_(self.vocab_head.weight)
            nn.init.zeros_(self.vocab_head.bias)

    def _encode_features(self, x: Tensor, s: Tensor, t: Tensor) -> Tensor:
        h = self.in_proj(x)
        cond = self.time_mlp(
            torch.cat(
                [sinusoidal_emb(s, self.hidden_dim), sinusoidal_emb(t, self.hidden_dim)],
                dim=-1,
            )
        )
        for block in self.blocks:
            h = block(h, cond)
        return self.final_norm(h)

    def forward(self, x: Tensor, s: Tensor, t: Tensor) -> Tensor:
        return self.out_proj(self._encode_features(x, s, t))

    def forward_logits(self, x: Tensor, s: Tensor, t: Tensor) -> Tensor:
        assert self.vocab_head is not None, "vocab_head requires vocab_size > 0"
        return self.vocab_head(self._encode_features(x, s, t))

    def forward_jvp(self, x: Tensor, s: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """Compute `(model(x, s, t), d/dt model(x, s, t))` with plain tensors for torch.compile."""
        h = self.in_proj(x)
        dh = torch.zeros_like(h)

        emb_s = sinusoidal_emb(s, self.hidden_dim)
        emb_t, d_emb_t = sinusoidal_emb_with_jvp(t, self.hidden_dim)
        c_in = torch.cat([emb_s, emb_t], dim=-1)
        dc_in = torch.cat([torch.zeros_like(emb_s), d_emb_t], dim=-1)

        l0, l1, l2 = self.time_mlp[0], self.time_mlp[2], self.time_mlp[4]
        assert isinstance(l0, nn.Linear) and isinstance(l1, nn.Linear) and isinstance(l2, nn.Linear)
        c0 = l0(c_in)
        dc0 = F.linear(dc_in, l0.weight)
        c0, dc0 = silu_jvp(c0, dc0)
        c1 = l1(c0)
        dc1 = F.linear(dc0, l1.weight)
        c1, dc1 = silu_jvp(c1, dc1)
        cond = l2(c1)
        dcond = F.linear(dc1, l2.weight)

        for block in self.blocks:
            h, dh = block.forward_jvp(h, dh, cond, dcond)

        fn_out, dfn_out = layernorm_jvp(
            h, dh, self.final_norm.eps, self.final_norm.weight, self.final_norm.bias
        )
        v = self.out_proj(fn_out)
        dv = F.linear(dfn_out, self.out_proj.weight)
        return v, dv
