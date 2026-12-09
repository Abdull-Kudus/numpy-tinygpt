"""Behavioural tests for TinyGPT, its tokenizer, batcher and optimiser."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinygpt import AdamW, Batcher, CharTokenizer, GPTConfig, TinyGPT, collect_python_source  # noqa: E402


def small_model(vocab=13, **kw):
    cfg = dict(vocab_size=vocab, block_size=16, n_layers=2, n_heads=2, dim=16, seed=0)
    cfg.update(kw)
    return TinyGPT(GPTConfig(**cfg))


def test_logits_shape_and_dtype():
    m = small_model()
    x = np.random.default_rng(0).integers(0, 13, (3, 10))
    out = m.forward(x)
    assert out.shape == (3, 10, 13)
    assert out.dtype == np.float32


def test_attention_is_causal():
    """Changing a later token must not change the logits at earlier positions."""
    m = small_model()
    rng = np.random.default_rng(1)
    x = rng.integers(0, 13, (1, 12))
    a = m.forward(x)
    x2 = x.copy()
    x2[0, 7:] = (x2[0, 7:] + 1) % 13
    b = m.forward(x2)
    np.testing.assert_allclose(a[0, :7], b[0, :7], atol=1e-6)
    assert not np.allclose(a[0, 7:], b[0, 7:])


def test_initial_loss_is_near_uniform():
    m = small_model(vocab=50)
    x = np.random.default_rng(2).integers(0, 50, (4, 16))
    assert abs(m.loss(x, x) - np.log(50)) < 0.1


def test_memorises_a_short_sequence():
    text = "def add(a, b):\n    return a + b\n"
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)
    m = small_model(vocab=tok.vocab_size, block_size=len(ids) - 1, dim=32)
    opt = AdamW(m, lr=1e-2, weight_decay=0.0)
    x, y = ids[None, :-1], ids[None, 1:]
    for _ in range(200):
        m.zero_grad()
        loss = m.loss(x, y)
        m.backward()
        opt.step()
    assert loss < 0.05
    out = tok.decode(m.generate(tok.encode("def "), len(text) - 4, temperature=0.01, rng=np.random.default_rng(0)))
    assert out == text


def test_grad_clipping_reports_preclip_norm():
    m = small_model()
    x = np.random.default_rng(3).integers(0, 13, (2, 8))
    m.zero_grad(); m.loss(x, x); m.backward()
    for _, _, g in m.parameters():
        g *= 1000.0                                  # force a huge gradient
    before = {k: p.copy() for k, p, _ in m.parameters()}
    opt = AdamW(m, lr=1e-3, weight_decay=0.0, clip=1.0)
    gnorm = opt.step()
    assert gnorm > 1.0
    # Adam's first step moves each weight by about lr regardless of scale: no blow-up
    worst = max(np.abs(p - before[k]).max() for k, p, _ in m.parameters())
    assert worst < 2e-3


def test_save_load_roundtrip(tmp_path):
    m = small_model()
    path = tmp_path / "ckpt.npz"
    m.save(path, extra={"chars": list("abc")})
    m2, extra = TinyGPT.load(path)
    x = np.random.default_rng(4).integers(0, 13, (2, 9))
    np.testing.assert_array_equal(m.forward(x), m2.forward(x))
    assert extra["chars"] == list("abc")
    assert m2.cfg == m.cfg


def test_tokenizer_roundtrip_and_unknowns():
    tok = CharTokenizer.from_text("print('hi')\n?")
    assert tok.decode(tok.encode("print('hi')")) == "print('hi')"
    assert tok.decode(tok.encode("Z")) == "?"          # unseen characters map to '?'


def test_batcher_targets_are_shifted_inputs():
    ids = np.arange(1000)
    x, y = Batcher(ids, block_size=8, batch_size=4, seed=0).get()
    assert x.shape == y.shape == (4, 8)
    np.testing.assert_array_equal(y, x + 1)


def test_corpus_is_ascii_python():
    text = collect_python_source(max_bytes=200_000)
    assert len(text) == 200_000
    assert all(32 <= ord(c) < 127 or c == "\n" for c in set(text))
    assert "def " in text and "import " in text
