"""A GPT-style decoder-only transformer with hand-written backprop, in NumPy.

Each building block is a ``Module`` that owns a ``params`` dict, a matching
``grads`` dict (gradients *accumulate* into it during ``backward``) and any
number of child modules.  ``forward`` caches what ``backward`` needs.
"""
import json
from dataclasses import asdict, dataclass

import numpy as np


# --------------------------------------------------------------------- base
class Module:
    def __init__(self):
        self.params = {}
        self.grads = {}
        self._children = []

    def add(self, name, module):
        self._children.append((name, module))
        setattr(self, name, module)
        return module

    def children(self):
        return list(self._children)

    def param(self, name, value):
        self.params[name] = value
        self.grads[name] = np.zeros_like(value)

    def parameters(self, prefix=""):
        """Yield ``(qualified_name, param, grad)`` for this module and all children."""
        for k in self.params:
            yield prefix + k, self.params[k], self.grads[k]
        for name, child in self._children:
            yield from child.parameters(prefix + name + ".")

    def modules(self):
        yield self
        for _, child in self._children:
            yield from child.modules()

    def zero_grad(self):
        for m in self.modules():
            for k, p in m.params.items():
                m.grads[k] = np.zeros_like(p)

    def num_params(self):
        return sum(p.size for _, p, _ in self.parameters())


# ------------------------------------------------------------------- layers
class Linear(Module):
    def __init__(self, n_in, n_out, rng, std=0.02, bias=True):
        super().__init__()
        self.param("W", (rng.standard_normal((n_in, n_out)) * std).astype(np.float32))
        if bias:
            self.param("b", np.zeros(n_out, np.float32))

    def forward(self, x):
        self.x = x
        y = x @ self.params["W"]
        return y + self.params["b"] if "b" in self.params else y

    def backward(self, dy):
        x2 = self.x.reshape(-1, self.x.shape[-1])
        d2 = dy.reshape(-1, dy.shape[-1])
        self.grads["W"] += x2.T @ d2
        if "b" in self.params:
            self.grads["b"] += d2.sum(0)
        return dy @ self.params["W"].T


class Embedding(Module):
    def __init__(self, n, dim, rng, std=0.02):
        super().__init__()
        self.param("W", (rng.standard_normal((n, dim)) * std).astype(np.float32))

    def forward(self, idx):
        self.idx = idx
        return self.params["W"][idx]

    def backward(self, dy):
        np.add.at(self.grads["W"], self.idx.reshape(-1), dy.reshape(-1, dy.shape[-1]))


class LayerNorm(Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.param("g", np.ones(dim, np.float32))
        self.param("b", np.zeros(dim, np.float32))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(-1, keepdims=True)
        xc = x - mu
        rstd = 1.0 / np.sqrt((xc * xc).mean(-1, keepdims=True) + self.eps)
        self.xhat, self.rstd = xc * rstd, rstd
        return self.xhat * self.params["g"] + self.params["b"]

    def backward(self, dy):
        xhat, rstd = self.xhat, self.rstd
        self.grads["g"] += (dy * xhat).reshape(-1, xhat.shape[-1]).sum(0)
        self.grads["b"] += dy.reshape(-1, dy.shape[-1]).sum(0)
        dxhat = dy * self.params["g"]
        return rstd * (dxhat - dxhat.mean(-1, keepdims=True) - xhat * (dxhat * xhat).mean(-1, keepdims=True))


_GELU_C = float(np.sqrt(2.0 / np.pi))   # Python float: keeps float32 arrays float32 under NumPy 2 promotion


class GELU(Module):
    """tanh approximation of GELU, as in GPT-2."""

    def forward(self, x):
        self.x = x
        self.t = np.tanh(_GELU_C * (x + 0.044715 * x ** 3))
        return 0.5 * x * (1.0 + self.t)

    def backward(self, dy):
        x, t = self.x, self.t
        return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * _GELU_C * (1.0 + 3 * 0.044715 * x * x))


class CausalSelfAttention(Module):
    def __init__(self, dim, n_heads, rng, proj_std):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.h, self.hd = n_heads, dim // n_heads
        self.add("qkv", Linear(dim, 3 * dim, rng))
        self.add("proj", Linear(dim, dim, rng, std=proj_std))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv.forward(x).reshape(B, T, 3, self.h, self.hd).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                                      # B,h,T,hd
        scale = 1.0 / float(np.sqrt(self.hd))
        s = (q @ k.transpose(0, 1, 3, 2)) * scale
        s = s + np.triu(np.full((T, T), -1e9, dtype=s.dtype), 1)            # causal mask
        s = s - s.max(-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(-1, keepdims=True)
        y = (p @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        self.cache = (q, k, v, p, scale)
        return self.proj.forward(y)

    def backward(self, dout):
        q, k, v, p, scale = self.cache
        B, h, T, hd = q.shape
        dy = self.proj.backward(dout).reshape(B, T, h, hd).transpose(0, 2, 1, 3)
        dp = dy @ v.transpose(0, 1, 3, 2)
        dv = p.transpose(0, 1, 3, 2) @ dy
        ds = p * (dp - (dp * p).sum(-1, keepdims=True)) * scale
        dq = ds @ k
        dk = ds.transpose(0, 1, 3, 2) @ q
        dqkv = np.stack([dq, dk, dv]).transpose(1, 3, 0, 2, 4).reshape(B, T, 3 * h * hd)
        return self.qkv.backward(dqkv)


class MLP(Module):
    def __init__(self, dim, rng, proj_std):
        super().__init__()
        self.add("fc", Linear(dim, 4 * dim, rng))
        self.add("act", GELU())
        self.add("proj", Linear(4 * dim, dim, rng, std=proj_std))

    def forward(self, x):
        return self.proj.forward(self.act.forward(self.fc.forward(x)))

    def backward(self, d):
        return self.fc.backward(self.act.backward(self.proj.backward(d)))


class Block(Module):
    """Pre-norm transformer block: x + attn(ln(x)), then x + mlp(ln(x))."""

    def __init__(self, dim, n_heads, rng, proj_std):
        super().__init__()
        self.add("ln1", LayerNorm(dim))
        self.add("attn", CausalSelfAttention(dim, n_heads, rng, proj_std))
        self.add("ln2", LayerNorm(dim))
        self.add("mlp", MLP(dim, rng, proj_std))

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        return x + self.mlp.forward(self.ln2.forward(x))

    def backward(self, d):
        d = d + self.ln2.backward(self.mlp.backward(d))
        return d + self.ln1.backward(self.attn.backward(d))


# -------------------------------------------------------------------- model
@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 96
    n_layers: int = 4
    n_heads: int = 4
    dim: int = 96
    seed: int = 0


class TinyGPT(Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        proj_std = 0.02 / np.sqrt(2 * cfg.n_layers)    # GPT-2 residual-projection scaling
        self.add("tok_emb", Embedding(cfg.vocab_size, cfg.dim, rng))
        self.add("pos_emb", Embedding(cfg.block_size, cfg.dim, rng))
        self.blocks = []
        for i in range(cfg.n_layers):
            self.blocks.append(self.add(f"block{i}", Block(cfg.dim, cfg.n_heads, rng, proj_std)))
        self.add("ln_f", LayerNorm(cfg.dim))
        self.add("head", Linear(cfg.dim, cfg.vocab_size, rng))

    # forward / loss / backward -------------------------------------------
    def forward(self, idx):
        """idx: (B, T) int array -> logits (B, T, vocab)."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        x = self.tok_emb.forward(idx) + self.pos_emb.forward(np.arange(T)[None, :].repeat(B, 0))
        for blk in self.blocks:
            x = blk.forward(x)
        return self.head.forward(self.ln_f.forward(x))

    def loss(self, idx, targets):
        """Mean next-character cross-entropy (a Python float). Caches for ``backward``."""
        logits = self.forward(idx)
        z = logits - logits.max(-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        n = targets.size
        flat_t = targets.reshape(-1)
        lp = logp.reshape(n, -1)
        loss = -lp[np.arange(n), flat_t].mean()
        dlogits = np.exp(lp)
        dlogits[np.arange(n), flat_t] -= 1.0
        self._dlogits = (dlogits / n).reshape(logits.shape).astype(logits.dtype)
        return float(loss)

    def backward(self):
        """Accumulate gradients of the last ``loss`` call into every ``grads`` dict."""
        d = self.ln_f.backward(self.head.backward(self._dlogits))
        for blk in reversed(self.blocks):
            d = blk.backward(d)
        self.tok_emb.backward(d)
        self.pos_emb.backward(d)

    # sampling -------------------------------------------------------------
    def generate(self, ids, n_new, temperature=1.0, top_k=None, rng=None):
        """Autoregressively extend the list ``ids`` by ``n_new`` tokens."""
        rng = rng if rng is not None else np.random.default_rng()
        ids = list(np.asarray(ids).reshape(-1))
        for _ in range(n_new):
            ctx = np.array(ids[-self.cfg.block_size:])[None, :]
            logits = self.forward(ctx)[0, -1].astype(np.float64) / max(temperature, 1e-6)
            if top_k is not None and top_k < logits.size:
                cutoff = np.partition(logits, -top_k)[-top_k]
                logits[logits < cutoff] = -np.inf
            p = np.exp(logits - logits.max())
            p /= p.sum()
            ids.append(int(rng.choice(p.size, p=p)))
        return ids

    # persistence ----------------------------------------------------------
    def save(self, path, extra=None):
        arrays = {name: p for name, p, _ in self.parameters()}
        meta = {"config": asdict(self.cfg), "extra": extra or {}}
        np.savez(path, __meta__=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path):
        """Return ``(model, extra)`` from a checkpoint written by ``save``."""
        with np.load(path) as f:
            meta = json.loads(str(f["__meta__"]))
            model = cls(GPTConfig(**meta["config"]))
            lookup = {}
            for m_name, m in _named_modules(model):
                for k in m.params:
                    lookup[m_name + k] = (m, k)
            for name, (m, k) in lookup.items():
                m.params[k] = f[name].astype(np.float32)
        model.zero_grad()
        return model, meta["extra"]


def _named_modules(module, prefix=""):
    yield prefix, module
    for name, child in module.children():
        yield from _named_modules(child, prefix + name + ".")
