"""One BiLSTM layer: fused_bilstm vs mlx.nn.LSTM, two fused_lstm calls, and PyTorch MPS.

    python benchmarks/bench_fused_bilstm.py            # PyTorch column needs torch
Wall time per call in ms, median of >= 25, the fastest in bold. fwd+bwd takes the
gradient with respect to the weights.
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
          (8, 128, 64, 256), (64, 128, 64, 256), (64, 32, 64, 512)]                      # large hidden size


def median_ms(fn, repeat=25, budget=1.0):
    for _ in range(3):
        fn()
    times, start = [], time.perf_counter()
    while len(times) < repeat or (time.perf_counter() - start < budget and len(times) < 200):
        if len(times) >= 9 and time.perf_counter() - start > 4 * budget:
            break  # only the slow baselines get here
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e3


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


def torch_ms(B, T, IN, H, train):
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
    return median_ms(run)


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
            ms = []
            for layer in layers:
                mx.clear_cache()
                try:
                    if layer is None:
                        ms.append(torch_ms(B, T, IN, H, train) if HAVE_TORCH else None)
                    elif train:
                        grad = mx.grad(lambda p: layer(x, *p).square().sum())
                        ms.append(median_ms(lambda: mx.eval(grad(p))))
                    else:
                        ms.append(median_ms(lambda: mx.eval(layer(x, *p))))
                except RuntimeError:       # over the 32 KB threadgroup memory limit
                    ms.append(None)
            best = min(m for m in ms if m is not None)
            cells = ["—" if m is None else f"**{m:.2f}**" if m == best else f"{m:.2f}" for m in ms]
            print(f"| {B} | {T} | {IN} | {H} | {'fwd+bwd' if train else 'fwd'} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
