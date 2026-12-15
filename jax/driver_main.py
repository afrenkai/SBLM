import argparse
import json
import time
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import jax
import jax.numpy as jnp
import numpy as np
from dit_stuff import SphericalDiT, l2_normalize
from train_dit import sample_bridge, train_chunk
import optax
import equinox as eqx


def parse_args():
    p = argparse.ArgumentParser(description="Train Spherical Schrödinger Bridge + Slim-LSD DiT on TinyStories")
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--emb-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--dataset-size", type=int, default=20000)
    p.add_argument("--save-samples", type=str, default="")
    return p.parse_args()


def main():
    args = parse_args()
    print(f"Devices: {jax.devices()} | Config: {vars(args)}")

    ds = load_dataset("roneneldan/TinyStories", split=f"train[:{args.dataset_size}]")
    tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size, special_tokens=["<PAD>", "<UNK>"]
    )
    tokenizer.train_from_iterator(ds["text"], trainer=trainer)
    pad_id = tokenizer.token_to_id("<PAD>")

    all_ids = np.full((len(ds), args.seq_len), pad_id, dtype=np.int32)
    for idx, enc in enumerate(tokenizer.encode_batch(ds["text"])):
        toks = enc.ids[: args.seq_len]
        all_ids[idx, : len(toks)] = toks
    all_ids_jnp = jnp.asarray(all_ids)

    key = jax.random.PRNGKey(67)
    k_emb, k_model, k_train = jax.random.split(key, 3)
    emb_weight = l2_normalize(jax.random.normal(k_emb, (args.vocab_size, args.emb_dim)))

    model = SphericalDiT(
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        n_heads=args.n_heads,
        seq_len=args.seq_len,
        key=k_model,
    )
    ema_model = model
    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.1,
        peak_value=args.lr,
        warmup_steps=min(2000, args.steps // 10),
        decay_steps=args.steps,
        end_value=args.lr * 0.05,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(lr_sched, weight_decay=1e-2),
    )
    opt_state = optimizer.init(eqx.filter((model, emb_weight), eqx.is_array))

    # 3. Training Loop (scanned chunks for fast XLA execution)
    chunk_size = min(args.eval_every, args.steps)
    n_chunks = args.steps // chunk_size
    t_start = time.time()

    for chunk_idx in range(1, n_chunks + 1):
        model, ema_model, emb_weight, opt_state, k_train, loss, (l_diag, l_slim, l_ce, l_unif) = train_chunk(
            model, ema_model, emb_weight, opt_state, optimizer, all_ids_jnp, k_train, args.batch_size, chunk_size
        )
        step = chunk_idx * chunk_size
        elapsed = time.time() - t_start
        print(
            f"Step {step:5d} ({elapsed:5.1f}s) | Loss: {loss:.4f} "
            f"(diag={l_diag:.4f}, slim={l_slim:.4f}, ce={l_ce:.4f}, unif={l_unif:.4f})",
            flush=True,
        )
        if step % (chunk_size * 2) == 0 or step == args.steps:
            preview = sample_bridge(
                ema_model,
                emb_weight,
                jax.random.PRNGKey(99),
                batch_size=1,
                seq_len=args.seq_len,
                n_steps=8,
                stochastic=False,
            )
            print(f"  [Preview ODE-8] {tokenizer.decode(preview[0].tolist())}", flush=True)

    # 4. Final Generation Comparison
    samples_by_nfe = {}
    for label, n_steps, stochastic in [
        ("ODE_8", 8, False),
        ("ODE_1", 1, False),
        ("Stochastic_8", 8, True),
    ]:
        gen_ids = sample_bridge(
            ema_model,
            emb_weight,
            jax.random.PRNGKey(99),
            batch_size=16,
            seq_len=args.seq_len,
            n_steps=n_steps,
            stochastic=stochastic,
        )
        texts = [tokenizer.decode(seq) for seq in gen_ids.tolist()]
        samples_by_nfe[label] = texts
        for i, txt in enumerate(texts[:2]):
            print(f"\n--- {label} | Sample {i+1} ---")
            print(txt)

    if args.save_samples:
        with open(args.save_samples, "w") as f:
            json.dump(samples_by_nfe, f, indent=2)
        print(f"\nSaved samples to {args.save_samples}")


if __name__ == "__main__":
    main()
