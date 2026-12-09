"""Turn assets/train_log.json (written by train.py) into the README figure.

    python plot_results.py
"""
import json
import math

import numpy as np

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def main(log_path="assets/train_log.json", out="assets/loss_curve.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log = json.load(open(log_path))
    tr = [(e["step"], e["train_loss"]) for e in log if "train_loss" in e]
    va = [(e["step"], e["val_loss"]) for e in log if "val_loss" in e]
    ts, tl = map(np.array, zip(*tr))
    vs, vl = map(np.array, zip(*va))

    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    ax.plot(ts, tl, color=BLUE, lw=1.5, alpha=0.9)
    ax.plot(vs, vl, color=ORANGE, lw=2, marker="o", ms=4)
    ax.annotate("train (single batch, every 50 steps)", (ts[-1], tl[-12:].min()), xytext=(-6, -22), textcoords="offset points",
                ha="right", color=INK, fontsize=9)
    ax.annotate(f"validation  {vl[-1]:.3f}", (vs[-1], vl[-1]), xytext=(-6, 12), textcoords="offset points",
                ha="right", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.set_yticks([0.8, 1.0, 1.5, 2, 3, 4], ["0.8", "1.0", "1.5", "2", "3", "4"])
    ax.set_ylim(0.65, 5)
    ax.set_xlabel("training step", color=INK2)
    ax.set_title("TinyGPT next-character cross-entropy (nats)", color=INK, loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}; final val loss {vl[-1]:.3f} nats = {vl[-1] / math.log(2):.3f} bits/char")


if __name__ == "__main__":
    main()
