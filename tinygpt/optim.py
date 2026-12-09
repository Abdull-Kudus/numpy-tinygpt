"""AdamW with global gradient-norm clipping."""
import numpy as np


class AdamW:
    def __init__(self, model, lr=3e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1, clip=1.0):
        self.model, self.lr, self.eps, self.wd, self.clip = model, lr, eps, weight_decay, clip
        self.b1, self.b2 = betas
        self.t = 0
        self.m, self.v = {}, {}

    def _slots(self):
        """(name, module, key) for every parameter; looked up fresh each step so that
        swapping arrays in ``module.params`` (e.g. a dtype cast) is safe."""
        def walk(mod, prefix):
            for k in mod.params:
                yield prefix + k, mod, k
            for name, child in mod.children():
                yield from walk(child, prefix + name + ".")
        return list(walk(self.model, ""))

    def step(self, lr=None):
        """Apply one update. Returns the global gradient norm *before* clipping."""
        lr = self.lr if lr is None else lr
        slots = self._slots()
        gnorm = float(np.sqrt(sum(float((m.grads[k].astype(np.float64) ** 2).sum()) for _, m, k in slots)))
        scale = min(1.0, self.clip / (gnorm + 1e-6)) if self.clip else 1.0
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for name, mod, k in slots:
            p, g = mod.params[k], mod.grads[k] * scale
            if name not in self.m:
                self.m[name], self.v[name] = np.zeros_like(p), np.zeros_like(p)
            m, v = self.m[name], self.v[name]
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            if self.wd and p.ndim >= 2:            # decay matrices/embeddings, not biases or LN gains
                p -= lr * self.wd * p
            p -= (lr / bc1) * m / (np.sqrt(v / bc2) + self.eps)
        return gnorm
