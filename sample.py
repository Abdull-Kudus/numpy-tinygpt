"""Generate Python-flavoured text from a trained TinyGPT checkpoint.

    python sample.py --prompt "def " --chars 400
    python sample.py --prompt "class Stack:" --temperature 0.6 --seed 3
"""
import argparse

import numpy as np

from tinygpt import CharTokenizer, TinyGPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/tinygpt.npz")
    ap.add_argument("--prompt", default="def ")
    ap.add_argument("--chars", type=int, default=400, help="number of new characters")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1, help="number of independent samples")
    args = ap.parse_args()

    model, extra = TinyGPT.load(args.ckpt)
    tok = CharTokenizer(extra["chars"])
    for i in range(args.n):
        rng = np.random.default_rng(args.seed + i)
        ids = model.generate(tok.encode(args.prompt), args.chars, temperature=args.temperature,
                             top_k=args.top_k, rng=rng)
        if args.n > 1:
            print(f"----- sample {i + 1} (seed {args.seed + i}) -----")
        print(tok.decode(ids))


if __name__ == "__main__":
    main()
