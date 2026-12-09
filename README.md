# numpy-tinygpt

A character-level, GPT-style transformer written from scratch in NumPy (no PyTorch, no TensorFlow, no autograd), trained on CPU on the Python standard library's own source code. Every backward pass is written by hand, and a finite-difference test checks every one of the model's parameters.

```python
class _Optionals(proxy_setpawn):
    """Abstract not but represent and return None type of an executed not be
        metaclass.append((self) case) -> mail.
```
<sub>A real sample (prompt `class `). It has the shape of Python and none of the meaning.</sub>

## Results

| | |
|---|---|
| Parameters | 475,296 |
| Training | 6,000 steps × 32 sequences × 96 characters (18.4 M characters, about 6.5 passes over the training text) |
| Training time | 28 min on 2 CPU cores (about 0.28 s per step) |
| **Validation loss** | **1.028 nats/char = 1.48 bits/char** (all 149,952 held-out characters) |
| Baselines on the same split | uniform 4.56 · unigram 3.28 · bigram 2.42 nats/char |

![Loss curve](assets/loss_curve.png)

**What it learns, step by step.** These are `def ` prompts, sampled during training (temperature 0.8, top-k 20):

| Step | Val loss | Sample |
|---:|---:|---|
| 0 | 4.54 | `def \B"$rm\bLrf%c"i1vZG?"&bi…` |
| 250 | 2.07 | `def ar a s mo de oin is.` ⏎ `infst. = irandectale_dst` |
| 1,000 | 1.50 | `def buffererered uscaplly so compthive` ⏎ `if self.sockie ==== tril_self.processs(…` |
| 3,000 | 1.24 | `def filename:` ⏎ `return func` ⏎ ⏎ `def _exception(s):` ⏎ `"""Console an slater any any surlead exception…` |
| 6,000 | 1.03 | `def extended_address([)]:]):` ⏎ `if not len(productor):` ⏎ `for name, version in process_end` |

First it learns the character set. Then it picks up words and indentation, and finally Python's structure: `def`/`return`, `self.`, `try`/`except`, docstrings, and mostly consistent 4-space indentation.

**Longer samples** from the final checkpoint. [`assets/samples.txt`](assets/samples.txt) has 500 characters for each of three prompts. Reproduce them with `python sample.py --prompt "import " --chars 500 --seed 0`:

```python
import package
        param.opint_params(help, member, state)
        if self._tempty_params.stdout.wrapped(pos, target):
            for self._win.warn(text)
            for name in type(condition, authority):
               b.__traceback.__init__(new_target, format)
            try:
                 self._stately_locals = connections
            except AttributeError as exc:
               self._args.arg_lobs()
            except BlockingIOError:
                return False
```

## Model

A pre-norm GPT-2-style decoder, all in [`tinygpt/model.py`](tinygpt/model.py):

```
token embedding (96 × 96) + learned position embedding (96 × 96)
→ 4 × [ x + CausalSelfAttention(LayerNorm(x))      4 heads × 24 dims
        x + MLP(LayerNorm(x)) ]                      96 → 384 → GELU → 96
→ LayerNorm → Linear 96 → 96 logits
```

- Every layer is a `Module` with a `params` dict, a matching `grads` dict and a hand-written `backward`. Gradients accumulate, as they do in PyTorch.
- The attention backward goes through the softmax:

  ```
  dS = P ⊙ (dP − rowsum(dP ⊙ P))
  ```

  It then splits into dQ, dK and dV and re-packs them into the fused `qkv` projection.
- Initialisation follows GPT-2: N(0, 0.02), with residual projections scaled by 1/√(2·n_layers).
- The optimiser is AdamW (β = 0.9, 0.99; weight decay 0.1 on matrices only) with global gradient-norm clipping at 1.0. The learning rate is 3e-3 with linear warm-up and cosine decay to 10%.
- Everything runs in float32. Constants are Python floats so NumPy 2's promotion rules don't silently upcast the model to float64, which costs about 2× in speed.

## Data

`collect_python_source()` in [`tinygpt/data.py`](tinygpt/data.py) reads the `.py` files of **your own Python installation's standard library**, found with `sysconfig`. The corpus is built locally and never downloaded or committed. It works as follows:

- It skips `site-packages` and the stdlib's own `test/` suites.
- It shuffles the files with a fixed seed.
- It turns tabs into four spaces and any non-ASCII character into `?`, for a 96-character vocabulary.
- It stops at 3 MB, then holds out the last 5% for validation.

The results above came from CPython 3.13's standard library, so another Python version will produce a slightly different corpus.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                       # 10 tests, about 2 s
python sample.py --prompt "def " --chars 400          # uses the committed checkpoint
python train.py --steps 6000           # retrain (about 30 min); writes checkpoints/ and assets/train_log.json
python plot_results.py                 # redraw assets/loss_curve.png from the log
python train.py --steps 300 --eval-every 100          # 2-minute smoke run
```

`train.py` options: `--layers --heads --dim --block --batch --lr --data-bytes --eval-every --out`.

## Tests

| File | What it checks |
|---|---|
| `tests/test_gradients.py` | Every parameter of a 2-layer, 2-head model (1,995 values) is compared, in float64, with central finite differences of the loss. Worst tensor relative error: 2.6e-6 (threshold 1e-5) |
| `tests/test_model.py` | Causal masking (changing a future token leaves past logits unchanged); initial loss ≈ ln(vocab); the model memorises and regenerates a short function exactly; gradient clipping; checkpoint round-trip; tokenizer, batcher and corpus checks |

## Layout

```
tinygpt/
  model.py        Module, Linear, Embedding, LayerNorm, GELU, CausalSelfAttention, MLP, Block, TinyGPT
  optim.py        AdamW + gradient clipping
  data.py         stdlib corpus, CharTokenizer, Batcher
train.py          training loop (warm-up + cosine LR, periodic eval + samples)
sample.py         text generation from a checkpoint
plot_results.py   loss-curve figure from assets/train_log.json
checkpoints/      trained weights (1.9 MB) + vocabulary
assets/           loss curve, train_log.json, train_stdout.txt, samples.txt, summary.json
tests/
```

## Licence

MIT. See [LICENSE](LICENSE).
