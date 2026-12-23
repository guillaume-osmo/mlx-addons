"""Correctness tests for the one-launch BiLSTM kernel.

Outputs and all gradients are checked against an eager LSTM run in float64 on the CPU.
"""
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest

from mlx_addons import BiLSTM, fused_bilstm, fused_bilstm_sequence


def _eager(x, Wx, Wh, bias):
    outs = []
    B, T, _ = x.shape
    H = Wh.shape[2]
    for d in range(Wh.shape[0]):
        h = c = mx.zeros((B, H), dtype=x.dtype)
        hs = [None] * T
        for t in range(T)[::-1] if d else range(T):
            i, f, g, o = mx.split(x[:, t] @ Wx[d].T + h @ Wh[d].T + bias[d], 4, axis=-1)
            c = mx.sigmoid(f) * c + mx.sigmoid(i) * mx.tanh(g)
            h = mx.sigmoid(o) * mx.tanh(c)
            hs[t] = h
        outs.append(mx.stack(hs, axis=1))
    return mx.concatenate(outs, axis=-1)


def _inputs(B, T, IN, H, D=2):
    r, s = np.random.default_rng(B + T + IN + H), H ** -0.5
    p = [r.normal(size=(B, T, IN)), r.uniform(-s, s, (D, 4 * H, IN)), r.uniform(-s, s, (D, 4 * H, H)),
         r.uniform(-s, s, (D, 4 * H))]
    return p, r.normal(size=(B, T, D * H))


def _rel(a, b):
    a, b = np.array(a, dtype=np.float64), np.array(b)
    return np.abs(a - b).max() / (np.abs(b).max() + 1e-12)


# (B, T, IN, H): batches that need padding, one step, long sequences, and hidden sizes that
# exercise both ways of passing state between steps (H=256 backward, H=512 both, use device memory).
CASES = [(8, 5, 16, 8), (1, 32, 64, 128), (13, 32, 64, 128), (512, 32, 64, 128), (64, 32, 256, 128),
         (48, 42, 27, 64), (16, 1, 64, 32), (16, 12, 40, 104), (32, 130, 64, 256), (16, 20, 64, 512)]


@pytest.mark.parametrize("B,T,IN,H", CASES)
@pytest.mark.parametrize("D", [2, 1])
def test_matches_float64_reference(B, T, IN, H, D):
    p, v = _inputs(B, T, IN, H, D)
    args = [mx.array(a, dtype=mx.float32) for a in p]
    cot = mx.array(v, dtype=mx.float32)
    out = fused_bilstm(*args)
    grads = mx.grad(lambda *a: mx.sum(fused_bilstm(*a) * cot), argnums=(0, 1, 2, 3))(*args)
    fwd_only = fused_bilstm_sequence(*args)
    mx.eval(out, grads, fwd_only)
    with mx.stream(mx.cpu):
        args64 = [mx.array(a, dtype=mx.float64) for a in p]
        cot64 = mx.array(v, dtype=mx.float64)
        ref = _eager(*args64)
        ref_grads = mx.grad(lambda *a: mx.sum(_eager(*a) * cot64), argnums=(0, 1, 2, 3))(*args64)
        mx.eval(ref, ref_grads)
    assert out.shape == (B, T, D * H)
    assert _rel(out, ref) < 1e-5
    assert _rel(fwd_only, ref) < 1e-5
    for g, r in zip(grads, ref_grads):
        assert _rel(g, r) < 1e-5 or np.abs(np.array(g) - np.array(r)).max() < 1e-7


def test_module_trains_under_compile_and_eval_matches():
    mx.random.seed(0)
    model = BiLSTM(16, 32, num_layers=2, dropout=0.1)
    x, y = mx.random.normal((24, 10, 16)), mx.random.normal((24, 10, 64)) * 0.1
    opt = optim.Adam(1e-2)
    state = [model.state, opt.state, mx.random.state]
    loss_and_grad = nn.value_and_grad(model, lambda x, y: nn.losses.mse_loss(model(x), y))

    def step(x, y):
        loss, grads = loss_and_grad(x, y)
        opt.update(model, grads)
        return loss

    step = mx.compile(step, inputs=state, outputs=state)
    losses = []
    for _ in range(30):
        losses.append(step(x, y))
        mx.eval(losses[-1], state)
    assert losses[-1].item() < 0.7 * losses[0].item()

    model.eval()
    ref = x
    for Wx, Wh, bias in zip(model.Wx, model.Wh, model.bias):
        ref = _eager(ref, Wx, Wh, bias)
    assert _rel(model(x), ref) < 1e-5


def test_rejects_unsupported_input():
    (x, Wx, Wh, b), _ = _inputs(8, 4, 8, 12)
    f32 = [mx.array(a, dtype=mx.float32) for a in (x, Wx, Wh, b)]
    with pytest.raises(ValueError, match="multiple of 8"):
        fused_bilstm(*f32)
    p, _ = _inputs(8, 4, 8, 16)
    with pytest.raises(ValueError, match="float32"):
        fused_bilstm(*[mx.array(a, dtype=mx.float16) for a in p])
    with pytest.raises(ValueError, match="multiple of 8"):
        BiLSTM(8, 12)
