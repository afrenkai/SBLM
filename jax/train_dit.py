import math
import equinox as eqx
import jax
import jax.numpy as jnp
from dit_stuff import SphericalDiT, loss_fn, l2_normalize
# ============================================================================
# 3. JIT-Compiled Training Step & Stochastic Bridge Sampler
# ============================================================================

def update_ema(ema_model: SphericalDiT, model: SphericalDiT, decay: float) -> SphericalDiT:
    ema_dyn, static = eqx.partition(ema_model, eqx.is_array)
    mod_dyn, _ = eqx.partition(model, eqx.is_array)
    new_dyn = jax.tree.map(lambda e, m: decay * e + (1.0 - decay) * m, ema_dyn, mod_dyn)
    return eqx.combine(new_dyn, static)


@eqx.filter_jit
def train_step(model, ema_model, emb_weight, opt_state, optimizer, token_ids, key, ema_decay: float = 0.995):
    (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        (model, emb_weight), ema_model, token_ids, key
    )
    updates, opt_state = optimizer.update(grads, opt_state, (model, emb_weight))
    model, emb_weight = eqx.apply_updates((model, emb_weight), updates)
    emb_weight = l2_normalize(emb_weight)
    ema_model = update_ema(ema_model, model, ema_decay)
    return model, ema_model, emb_weight, opt_state, loss, aux


@eqx.filter_jit
def train_chunk(
    model: SphericalDiT,
    ema_model: SphericalDiT,
    emb_weight: jax.Array,
    opt_state,
    optimizer,
    all_ids: jax.Array,
    key: jax.Array,
    batch_size: int,
    n_steps: int,
    ema_decay: float = 0.995,
):
    n_data = all_ids.shape[0]
    dyn_init, static_params = eqx.partition((model, emb_weight), eqx.is_array)
    dyn_ema_init, static_ema = eqx.partition(ema_model, eqx.is_array)

    def step_fn(carry, _):
        dyn_params, dyn_ema, opt_st, k = carry
        k, k_batch, k_step = jax.random.split(k, 3)
        batch_idx = jax.random.randint(k_batch, (batch_size,), 0, n_data)
        batch_ids = all_ids[batch_idx]

        cur_params = eqx.combine(dyn_params, static_params)
        cur_ema = eqx.combine(dyn_ema, static_ema)
        (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            cur_params, cur_ema, batch_ids, k_step
        )
        updates, opt_st = optimizer.update(grads, opt_st, cur_params)
        new_model, new_emb = eqx.apply_updates(cur_params, updates)
        new_emb = l2_normalize(new_emb)
        new_dyn, _ = eqx.partition((new_model, new_emb), eqx.is_array)
        new_mod_dyn, _ = eqx.partition(new_model, eqx.is_array)
        new_ema_dyn = jax.tree.map(
            lambda e, m: ema_decay * e + (1.0 - ema_decay) * m, dyn_ema, new_mod_dyn
        )
        return (new_dyn, new_ema_dyn, opt_st, k), (loss, aux)

    (dyn_final, dyn_ema_final, opt_state, key), (losses, auxes) = jax.lax.scan(
        step_fn, (dyn_init, dyn_ema_init, opt_state, key), None, length=n_steps
    )
    model_final, emb_final = eqx.combine(dyn_final, static_params)
    ema_final = eqx.combine(dyn_ema_final, static_ema)
    return (
        model_final,
        ema_final,
        emb_final,
        opt_state,
        key,
        jnp.mean(losses),
        jax.tree.map(jnp.mean, auxes),
    )


@eqx.filter_jit
def sample_bridge(
    model: SphericalDiT,
    emb_weight: jax.Array,
    key: jax.Array,
    batch_size: int = 4,
    seq_len: int = 32,
    n_steps: int = 8,
    sigma: float = 0.05,
    stochastic: bool = False,
):
    D = emb_weight.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(D)
    k_init, k_loop = jax.random.split(key)
    x = jax.random.normal(k_init, (batch_size, seq_len, D)) * inv_sqrt_d
    ts = jnp.linspace(1e-2, 1.0, n_steps + 1)

    def body_fn(i, carry):
        x_curr, k = carry
        k, k_noise = jax.random.split(k)
        s = jnp.full((batch_size,), ts[i])
        t = jnp.full((batch_size,), ts[i + 1])

        if stochastic:
            # Brownian bridge conditional resample using flow-map endpoint prediction (s -> 1)
            ones = jnp.ones((batch_size,))
            v_s1 = jax.vmap(model)(x_curr, s, ones)
            x_next = x_curr + (ts[i + 1] - ts[i]) * v_s1
            noise_scale = (sigma * inv_sqrt_d) * jnp.sqrt(
                jnp.maximum((ts[i + 1] - ts[i]) * (1.0 - ts[i + 1]) / (1.0 - ts[i]), 0.0)
            )
            x_next = jnp.where(
                i < n_steps - 1,
                x_next + noise_scale * jax.random.normal(k_noise, x_curr.shape),
                x_next,
            )
        else:
            # Deterministic Slim-LSD flow map ODE step (s -> t)
            v_st = jax.vmap(model)(x_curr, s, t)
            x_next = x_curr + (ts[i + 1] - ts[i]) * v_st

        return (x_next, k)

    x_final, _ = jax.lax.fori_loop(0, n_steps, body_fn, (x, k_loop))

    # Project onto S^(D-1) and decode via nearest-neighbor cosine similarity
    x_sphere = l2_normalize(x_final)
    emb_norm = l2_normalize(emb_weight)
    logits = jnp.einsum("bld,vd->blv", x_sphere, emb_norm)
    return jnp.argmax(logits, axis=-1)


