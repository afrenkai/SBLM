import math
import jax
import jax.numpy as jnp
import equinox as eqx
import optax

def sinusoidal_emb(t: jax.Array, dim: int, scale: float = 2.0 * math.pi) -> jax.Array:
    half = dim // 2
    freqs = jnp.exp(-math.log(10000.0) * jnp.arange(half) / half)
    args = (t * scale) * freqs
    return jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)


def apply_yarn_rope(
    q: jax.Array,
    k: jax.Array,
    orig_seq_len: int,
    base: float = 10000.0,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> tuple[jax.Array, jax.Array, float]:
    """Apply YaRN rotary position embeddings to q, k of shape [L, n_heads, head_dim]."""
    L, _, head_dim = q.shape
    half = head_dim // 2
    scale = max(1.0, L / orig_seq_len)

    # NTK-by-parts frequency interpolation
    inv_freq = base ** (-jnp.arange(0, half, dtype=jnp.float32) / half)
    wavelength = 2.0 * math.pi / inv_freq
    ratio = orig_seq_len / wavelength
    ramp = jnp.clip((ratio - alpha) / (beta - alpha), 0.0, 1.0)
    yarn_freq = (1.0 - ramp) * (inv_freq / scale) + ramp * inv_freq

    pos = jnp.arange(L, dtype=jnp.float32)
    angles = pos[:, None] * yarn_freq[None, :]  # [L, half]
    cos = jnp.cos(angles)[:, None, :]
    sin = jnp.sin(angles)[:, None, :]

    def rotate(x):
        x1, x2 = x[..., :half], x[..., half:]
        return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

    mscale = 0.1 * math.log(scale) + 1.0
    return rotate(q), rotate(k), mscale


class DiTBlock(eqx.Module):
    norm1: eqx.nn.LayerNorm
    norm2: eqx.nn.LayerNorm
    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear
    mlp1: eqx.nn.Linear
    mlp2: eqx.nn.Linear
    adaLN: eqx.nn.Linear
    n_heads: int = eqx.field(static=True)
    orig_seq_len: int = eqx.field(static=True)

    def __init__(self, hidden_dim: int, n_heads: int, orig_seq_len: int, key: jax.Array):
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        self.n_heads = n_heads
        self.orig_seq_len = orig_seq_len
        self.norm1 = eqx.nn.LayerNorm(hidden_dim, use_weight=False, use_bias=False)
        self.norm2 = eqx.nn.LayerNorm(hidden_dim, use_weight=False, use_bias=False)
        self.qkv = eqx.nn.Linear(hidden_dim, hidden_dim * 3, key=k1)
        self.proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=k2)
        self.mlp1 = eqx.nn.Linear(hidden_dim, hidden_dim * 4, key=k3)
        self.mlp2 = eqx.nn.Linear(hidden_dim * 4, hidden_dim, key=k4)

        # adaLN-Zero: initialize projection to zero for stable early training
        ada = eqx.nn.Linear(hidden_dim, hidden_dim * 6, key=k5)
        self.adaLN = eqx.tree_at(
            lambda l: (l.weight, l.bias),
            ada,
            (jnp.zeros_like(ada.weight), jnp.zeros_like(ada.bias)),
        )

    def __call__(self, x: jax.Array, cond: jax.Array) -> jax.Array:
        # x: [L, H], cond: [H]
        L, H = x.shape
        head_dim = H // self.n_heads

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(
            self.adaLN(jax.nn.silu(cond)), 6, axis=-1
        )

        # Modulated Self-Attention with YaRN RoPE (raw einsum for clean jax.jvp support)
        h = jax.vmap(self.norm1)(x) * (1.0 + scale_msa) + shift_msa
        qkv = jax.vmap(self.qkv)(h).reshape(L, 3, self.n_heads, head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q, k, mscale = apply_yarn_rope(q, k, self.orig_seq_len)

        attn_logits = (jnp.einsum("ihd,jhd->hij", q, k) / math.sqrt(head_dim)) * (mscale ** 2)
        attn_weights = jax.nn.softmax(attn_logits, axis=-1)
        attn_out = jnp.einsum("hij,jhd->ihd", attn_weights, v).reshape(L, H)
        x = x + gate_msa * jax.vmap(self.proj)(attn_out)

        # Modulated MLP
        h = jax.vmap(self.norm2)(x) * (1.0 + scale_mlp) + shift_mlp
        h = jax.vmap(self.mlp2)(jax.nn.gelu(jax.vmap(self.mlp1)(h)))
        x = x + gate_mlp * h
        return x


class SphericalDiT(eqx.Module):
    in_proj: eqx.nn.Linear
    time_mlp: eqx.nn.MLP
    blocks: list[DiTBlock]
    final_norm: eqx.nn.LayerNorm
    out_proj: eqx.nn.Linear
    hidden_dim: int = eqx.field(static=True)

    def __init__(
        self,
        emb_dim: int = 16,
        hidden_dim: int = 256,
        depth: int = 6,
        n_heads: int = 4,
        seq_len: int = 128,
        key: jax.Array = jax.random.PRNGKey(0),
    ):
        keys = jax.random.split(key, depth + 3)
        self.hidden_dim = hidden_dim
        self.in_proj = eqx.nn.Linear(emb_dim, hidden_dim, key=keys[0])
        self.time_mlp = eqx.nn.MLP(
            in_size=hidden_dim * 2,
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.silu,
            key=keys[1],
        )
        self.blocks = [
            DiTBlock(hidden_dim, n_heads, orig_seq_len=seq_len, key=keys[i + 2])
            for i in range(depth)
        ]
        self.final_norm = eqx.nn.LayerNorm(hidden_dim)
        self.out_proj = eqx.nn.Linear(hidden_dim, emb_dim, key=keys[-1])

    def __call__(self, x: jax.Array, s: jax.Array, t: jax.Array) -> jax.Array:
        # Unbatched: x [L, D], s scalar, t scalar
        h = jax.vmap(self.in_proj)(x)
        cond = self.time_mlp(
            jnp.concatenate(
                [sinusoidal_emb(s, self.hidden_dim), sinusoidal_emb(t, self.hidden_dim)],
                axis=-1,
            )
        )
        for block in self.blocks:
            h = block(h, cond)
        return jax.vmap(self.out_proj)(jax.vmap(self.final_norm)(h))


# ============================================================================
# 2. Spherical Schrödinger Bridge + Slim-LSD Loss
# ============================================================================

def l2_normalize(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), eps)


def sample_logit_normal(
    key: jax.Array,
    shape: tuple[int, ...],
    mean: float = 0.0,
    std: float = 1.0,
    eps_t: float = 1e-2,
) -> jax.Array:
    t = jax.nn.sigmoid(mean + std * jax.random.normal(key, shape))
    return jnp.clip(t, eps_t, 1.0 - eps_t)


def loss_fn(
    params: tuple[SphericalDiT, jax.Array],
    ema_model: SphericalDiT,
    token_ids: jax.Array,       # [B, L]
    key: jax.Array,
    sigma: float = 0.05,
    diag_frac: float = 0.875,
    eps_t: float = 1e-2,
    logit_std: float = 1.0,
    ce_weight: float = 0.5,
    unif_weight: float = 0.3,
):
    model, emb_weight = params
    emb_norm = l2_normalize(emb_weight)  # [V, D] on S^(D-1)
    V, D = emb_norm.shape
    B, L = token_ids.shape
    B_diag = int(B * diag_frac)
    B_off = B - B_diag
    inv_sqrt_d = 1.0 / math.sqrt(D)

    k_x0d, k_td, k_epsd, k_x0o, k_u1, k_u2, k_epso = jax.random.split(key, 7)
    # Stop-gradient on x1 in flow targets so MSE never pulls token embeddings together
    x1 = jax.lax.stop_gradient(emb_norm[token_ids])  # [B, L, D] on S^(D-1)

    # --- 1. Diagonal Batch (s = t): Brownian Bridge Flow Matching ---
    x1_d, tok_d = x1[:B_diag], token_ids[:B_diag]
    x0_d = jax.random.normal(k_x0d, x1_d.shape) * inv_sqrt_d
    t_d = sample_logit_normal(k_td, (B_diag,), std=logit_std, eps_t=eps_t)
    t_v = t_d[:, None, None]

    eps_d = jax.random.normal(k_epsd, x1_d.shape) * inv_sqrt_d
    x_t = (1.0 - t_v) * x0_d + t_v * x1_d + sigma * jnp.sqrt(t_v * (1.0 - t_v)) * eps_d
    u_t = (x1_d - x0_d) + ((1.0 - 2.0 * t_v) / (2.0 * jnp.sqrt(t_v * (1.0 - t_v)))) * sigma * eps_d

    v_diag = jax.vmap(model)(x_t, t_d, t_d)
    loss_diag = jnp.mean(jnp.sum((v_diag - u_t) ** 2, axis=-1))

    # Hyperspherical rounding loss on implied clean endpoint, weighted toward t -> 1
    x1_hat = l2_normalize(x_t + (1.0 - t_v) * v_diag)
    logits_d = jnp.einsum("bld,vd->blv", x1_hat, emb_norm) / 0.1
    ce_d = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits_d, tok_d), axis=-1)
    loss_ce = jnp.mean((t_d ** 2) * ce_d)

    # --- 2. Off-Diagonal Batch (s < t): Official Genentech Slim-LSD (stopgrad_type='simp') ---
    x1_o = x1[B_diag:]
    x0_o = jax.random.normal(k_x0o, x1_o.shape) * inv_sqrt_d
    u1 = sample_logit_normal(k_u1, (B_off,), std=logit_std, eps_t=eps_t)
    u2 = sample_logit_normal(k_u2, (B_off,), std=logit_std, eps_t=eps_t)
    s_o, t_o = jnp.minimum(u1, u2), jnp.maximum(u1, u2)
    s_v, t_v_o = s_o[:, None, None], t_o[:, None, None]

    eps_o = jax.random.normal(k_epso, x1_o.shape) * inv_sqrt_d
    x_s = (1.0 - s_v) * x0_o + s_v * x1_o + sigma * jnp.sqrt(s_v * (1.0 - s_v)) * eps_o

    # Single JVP on live `model` (no EMA delay); stopgrad on dv_dt and target v_tt
    del ema_model
    def fn_t(t_in):
        return jax.vmap(model)(x_s, s_o, t_in)

    v_st, dv_dt = jax.jvp(fn_t, (t_o,), (jnp.ones_like(t_o),))
    left = v_st + (t_v_o - s_v) * jax.lax.stop_gradient(dv_dt)
    X_st = x_s + (t_v_o - s_v) * jax.lax.stop_gradient(v_st)
    right = jax.lax.stop_gradient(jax.vmap(model)(X_st, t_o, t_o))
    sq_slim = jnp.sum((left - right) ** 2, axis=-1)
    adp_wt = jax.lax.stop_gradient((sq_slim + 1e-3) ** 0.75)
    loss_slim = jnp.mean(sq_slim / adp_wt)

    # Pairwise spherical uniformity anti-collapse on S^(D-1) (no slicing)
    sim = emb_norm @ emb_norm.T
    logits_unif = 4.0 * sim - 1e9 * jnp.eye(V)
    loss_unif = jax.scipy.special.logsumexp(logits_unif) - math.log(V * (V - 1))

    # Weight diag and slim by their true batch fractions (B_diag/B vs B_off/B)
    w_diag = B_diag / B
    w_slim = B_off / B
    total_loss = (
        w_diag * loss_diag
        + w_slim * loss_slim
        + ce_weight * loss_ce
        + unif_weight * loss_unif
    )
    return total_loss, (loss_diag, loss_slim, loss_ce, loss_unif)




