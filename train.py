"""Train TinyGPT on Python source code, on a CPU, with nothing but NumPy.

    python train.py --steps 3000
"""
import argparse
import json
import math
import os
import time

import numpy as np

from tinygpt import TinyGPT, GPTConfig, AdamW, CharTokenizer, Batcher, collect_python_source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=96)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--data-bytes", type=int, default=3_000_000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--out", default="checkpoints/tinygpt.npz")
    args = ap.parse_args()

    text = collect_python_source(max_bytes=args.data_bytes)
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)
    split = int(0.95 * len(ids))
    train, val = Batcher(ids[:split], args.block, args.batch, seed=1), Batcher(ids[split:], args.block, args.batch, seed=2)
    print(f"corpus: {len(text):,} chars, vocab {tok.vocab_size}, train {split:,} / val {len(ids) - split:,}")

    cfg = GPTConfig(tok.vocab_size, args.block, args.layers, args.heads, args.dim)
    model = TinyGPT(cfg)
    opt = AdamW(model, lr=args.lr)
    print(f"model: {model.num_params():,} parameters, config {cfg}")

    warmup = max(1, args.steps // 30)
    lr_at = lambda s: args.lr * min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / args.steps)))

    log, t0 = [], time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            vl = np.mean([model.loss(*val.get()) for _ in range(8)])
            log.append({"step": step, "val_loss": float(vl), "elapsed_s": round(time.time() - t0, 1)})
            print(f"step {step:5d} | val loss {vl:.3f} | {time.time() - t0:6.0f}s")
            sample = tok.decode(model.generate(tok.encode("def "), 120, temperature=0.8, top_k=20, rng=np.random.default_rng(step)))
            log[-1]["sample"] = sample
        if step == args.steps:
            break
        x, y = train.get()
        model.zero_grad()
        loss = model.loss(x, y)
        model.backward()
        gnorm = opt.step(lr=lr_at(step))
        if step % 50 == 0:
            log.append({"step": step, "train_loss": loss, "grad_norm": round(gnorm, 3), "lr": lr_at(step)})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out, extra={"chars": tok.chars, "train_args": vars(args)})
    os.makedirs("assets", exist_ok=True)
    with open("assets/train_log.json", "w") as f:
        json.dump(log, f, indent=1)
    print(f"saved {args.out} in {time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
