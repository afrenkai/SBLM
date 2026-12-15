import torch
import torch.nn as nn
from torch import Tensor

from dit_block import DiTBlock
from embeddings import sinusoidal_emb


class SphericalDiT(nn.Module):
    def __init__(
        self,
        emb_dim: int = 16,
        h_dim: int = 256,
        depth: int = 6,
        n_heads: int = 4,
        seq_len: int = 128,
        qk_norm: bool = False,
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

    def forward(self, x: Tensor, s: Tensor, t: Tensor) -> Tensor:
        h = self.in_proj(x)
        cond = self.time_mlp(
            torch.cat(
                [sinusoidal_emb(s, self.hidden_dim), sinusoidal_emb(t, self.hidden_dim)],
                dim=-1,
            )
        )
        for block in self.blocks:
            h = block(h, cond)
        return self.out_proj(self.final_norm(h))
