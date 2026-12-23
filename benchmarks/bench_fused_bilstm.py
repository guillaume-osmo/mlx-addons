"""One BiLSTM layer: fused_bilstm vs mlx.nn.LSTM, two fused_lstm calls, and PyTorch MPS.

    python benchmarks/bench_fused_bilstm.py            # PyTorch column needs torch
Wall time per call in ms: the fastest call, then the median in brackets. fwd+bwd takes the
gradient with respect to the weights. The versions take turns in short bursts, each after an
uncounted warm-up call, so whatever else is using the GPU hits all of them alike. The fastest
call is the best estimate of the time on an idle GPU; the median shows the cost of sharing it.
"""
import statistics
import time

import mlx.core as mx
import mlx.nn as nn

from mlx_addons import fused_bilstm, fused_bilstm_sequence, fused_lstm, fused_lstm_sequence

try:
    import torch
    HAVE_TORCH = torch.backends.mps.is_available()
except ImportError:
    HAVE_TORCH = False

# B, T, IN, H
SHAPES = [(1, 32, 64, 128), (64, 32, 64, 128), (512, 32, 64, 128), (4096, 32, 64, 128),  # a small tagger
          (512, 32, 256, 128),                                                           # its second layer
          (32, 64, 128, 64), (512, 64, 128, 64),                                         # small hidden size
          (8, 128, 64, 256), (64, 128, 64, 256),
          (8, 32, 64, 384), (64, 32, 64, 384),                                           # one launch per step
          (8, 32, 64, 512), (64, 32, 64, 512), (256, 32, 64, 512),
          (8, 32, 64, 1024), (64, 32, 64, 1024)]


def race(fns, rounds=8, burst=4, budget=5.0):
    """(fastest, median) ms of each function, or None if it cannot run: over the 32 KB
    threadgroup memory limit, or no torch."""
    mx.clear_cache()
    times = []
    for fn in fns:
        try:
            for _ in range(2):
                fn()
            times.append([])
        except (RuntimeError, TypeError):
            times.append(None)
    start, done = time.perf_counter(), 0
    while done < 3 or (done < rounds and time.perf_counter() - start < budget):
        for fn, ts in zip(fns, times):
            if ts is None:
                continue
            fn()
            for _ in range(burst):
                t = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t) * 1e3)
        done += 1
    return [ts and (min(ts), statistics.median(ts)) for ts in times]


def both_ways(layer):
    def run(x, Wx, Wh, b):
        back = layer(x[:, ::-1], Wx[1], Wh[1], b[1])[:, ::-1]
        return mx.concatenate([layer(x, Wx[0], Wh[0], b[0]), back], axis=-1)
    return run


def nn_lstm(x, Wx, Wh, b):
    layer = nn.LSTM(1, 8)
    layer.Wx, layer.Wh, layer.bias = Wx, Wh, b
    return layer(x)[0]


def trainable_fused(x, Wx, Wh, b):
    zero = mx.zeros((x.shape[0], Wh.shape[1]))
    return fused_lstm(x, Wx, Wh, b, zero, zero)


def torch_call(B, T, IN, H, train):
    if not HAVE_TORCH:
        return None
    layer = torch.nn.LSTM(IN, H, batch_first=True, bidirectional=True).to("mps")
    x = torch.randn(B, T, IN, device="mps")

    def run():
        if train:
            layer.zero_grad()
            layer(x)[0].square().sum().backward()
        else:
            with torch.no_grad():
                layer(x)
        torch.mps.synchronize()
    return run


def mlx_call(layer, x, p, train):
    if train:
        grad = mx.grad(lambda p: layer(x, *p).square().sum())
        return lambda: mx.eval(grad(p))
    return lambda: mx.eval(layer(x, *p))


def main():
    names = ["mlx.nn.LSTM", "PyTorch MPS", "2x fused_lstm", "fused_bilstm"]
    print("| B | T | IN | H | pass | " + " | ".join(names) + " |\n|---:|---:|---:|---:|---|" + "---:|" * 4)
    for B, T, IN, H in SHAPES:
        s = H ** -0.5
        x = mx.random.normal((B, T, IN))
        p = [mx.random.uniform(-s, s, k) for k in ((2, 4 * H, IN), (2, 4 * H, H), (2, 4 * H))]
        mx.eval(x, p)
        for train in (False, True):
            layers = [both_ways(nn_lstm), None, both_ways(trainable_fused if train else fused_lstm_sequence),
                      fused_bilstm if train else fused_bilstm_sequence]
            ms = race([torch_call(B, T, IN, H, train) if layer is None else mlx_call(layer, x, p, train)
                       for layer in layers])
            best = min(m[0] for m in ms if m)
            cells = ["—" if not m else f"**{m[0]:.2f}** ({m[1]:.2f})" if m[0] == best else f"{m[0]:.2f} ({m[1]:.2f})"
                     for m in ms]
            print(f"| {B} | {T} | {IN} | {H} | {'fwd+bwd' if train else 'fwd'} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
