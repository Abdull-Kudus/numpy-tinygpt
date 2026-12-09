"""Corpus (the local Python standard library), tokenizer and batching."""
import os
import random
import sysconfig

import numpy as np

SKIP_DIRS = {"site-packages", "dist-packages", "test", "tests", "idle_test", "__pycache__"}


def stdlib_dir():
    return sysconfig.get_paths()["stdlib"]


def collect_python_source(max_bytes=3_000_000, root=None, seed=0, max_file_bytes=150_000):
    """Concatenate ``.py`` files from the Python standard library on this machine.

    * Third-party packages and the stdlib's own test suites are skipped.
    * Files are shuffled with a fixed seed so a size cap still gives a varied mix
      rather than everything that sorts first alphabetically.
    * Tabs become four spaces and any non-ASCII character becomes ``?``, which
      keeps the vocabulary to about 100 printable ASCII characters.
    """
    root = root or stdlib_dir()
    paths = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                p = os.path.join(dirpath, fn)
                if os.path.getsize(p) <= max_file_bytes:
                    paths.append(p)
    random.Random(seed).shuffle(paths)
    chunks, total = [], 0
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                src = f.read()
        except (UnicodeDecodeError, OSError):
            continue
        src = src.replace("\t", "    ").replace("\r\n", "\n")
        src = "".join(c if (32 <= ord(c) < 127 or c == "\n") else "?" for c in src)
        chunks.append(src.rstrip() + "\n\n\n")
        total += len(chunks[-1])
        if total >= max_bytes:
            break
    return "".join(chunks)[:max_bytes]


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.unk = self.stoi.get("?", 0)

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        return np.array([self.stoi.get(c, self.unk) for c in s], dtype=np.int64)

    def decode(self, ids):
        return "".join(self.chars[int(i)] for i in ids)


class Batcher:
    """Random contiguous windows: ``get()`` returns inputs ``x`` and next-char targets ``y``."""

    def __init__(self, ids, block_size, batch_size, seed=0):
        assert len(ids) > block_size + 1, "corpus shorter than one block"
        self.ids = np.asarray(ids)
        self.block, self.batch = block_size, batch_size
        self.rng = np.random.default_rng(seed)

    def get(self):
        starts = self.rng.integers(0, len(self.ids) - self.block - 1, self.batch)
        offs = np.arange(self.block)
        x = self.ids[starts[:, None] + offs]
        y = self.ids[starts[:, None] + offs + 1]
        return x, y
