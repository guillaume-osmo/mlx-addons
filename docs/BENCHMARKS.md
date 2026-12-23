# Benchmarks

Every measured table for [mlx-addons](../README.md), with its hardware and
methodology. The [README's crossover table](../README.md#read-this-before-you-benchmark-it)
summarises where each path stops winning; this file is the evidence.

**Methodology.** Unless a table says otherwise: Apple M3 Max, `mx.clear_cache()`
between runs, float32. The SYRK numbers are M4 Pro. Below 4096 the
sub-millisecond shapes swing ±15% at `repeat=10` — use `repeat ≥ 25`, or you
will measure noise and report it as a regression.

---

## linalg

### Cholesky solve — batch = 10,000

| k | CPU (ms) | GPU (ms) | Speedup |
|---:|---:|---:|---:|
| 5 | 7.7 | 0.63 | **12×** |
| 15 | 24.8 | 0.97 | **26×** |
| 30 | 72.0 | 2.20 | **33×** |
| 48 | 176.4 | 10.51 | **17×** |
| 64 | 310.7 | 29.62 | **10×** |
| 80 | 569.4 | 66.64 | **9×** |

Above k = 80 the blocked algorithm takes over (80-block Cholesky + GPU matmul),
so there is no size ceiling — batch = 1,000:

| k | CPU (ms) | GPU (ms) | Speedup |
|---:|---:|---:|---:|
| 128 | 102.2 | 14.4 | **7×** |
| 256 | 436.5 | 59.9 | **7×** |
| 512 | 1691.1 | 222.3 | **8×** |

### QR factorization — batch = 10,000

Threadgroup-cooperative Metal kernel, shared memory for both Q and R,
Householder reflectors applied in parallel across rows and columns.

| k | CPU (ms) | GPU (ms) | Speedup |
|---:|---:|---:|---:|
| 16 | 26.4 | 0.85 | **31×** |
| 20 | 35.6 | 1.43 | **25×** |
| 32 | 75.1 | 7.55 | **10×** |
| 48 | 155.4 | 32.94 | **5×** |
| 63 | 294.4 | 93.20 | **3×** |

**k > 63 falls back to CPU LAPACK.** The 32 KB threadgroup limit fits two k×k
matrices up to k = 63.

### Randomized truncated SVD (Halko–Martinsson–Tropp)

Metal matmul for range-finding, projection and lift; MLX CPU stream for the QR
on the `(n, k+p)` basis and the small `(k+p, m)` final SVD. Subspace iteration
with re-orthogonalization (HMT Algorithm 4.4).

| Matrix shape | k | scipy ARPACK | sklearn randomized | MLX full CPU SVD | **rSVD** |
|:---|---:|---:|---:|---:|---:|
| (633, 128) | 32 | 394 ms | 501 ms | 12 ms | **8 ms** |
| (2000, 512) | 32 | 13.1 s | 1.4 s | 92 ms | **12 ms** |
| (5000, 1024) | 64 | 21.6 s | 3.9 s | 928 ms | **46 ms** |
| (10000, 2048) | 32 | ~30 s † | 3.4 s | 4.4 s | **59 ms** |

† ARPACK is skipped above 5000×1024 in the default benchmark — 30+ s per call.

**Batched**, at (n = 500, m = 128, k = 16). B independent truncations cost far
less than B calls, because all four matmuls go through one Metal dispatch and
the QR/SVD use batched LAPACK:

| batch | serial loop | **batched** | speedup |
|---:|---:|---:|---:|
| 1 | 3.8 ms | 5.7 ms | 0.66× |
| 4 | 19.9 ms | 6.7 ms | **3.0×** |
| 8 | 34.7 ms | 9.5 ms | **3.6×** |
| 16 | 66.3 ms | 12.2 ms | **5.4×** |
| 32 | 128.3 ms | 23.0 ms | **5.6×** |

**Batch 1 loses.** Use a serial loop below batch 4.

### `jacobi_eigh` vs MLX's CPU-stream `eigh`

Best of the two kernels, by batch size B:

| B | k=8 | k=16 | k=24 | k=32 |
|---:|---:|---:|---:|---:|
| 100 | 0.44× | 0.81× | 0.83× | 0.80× |
| 500 | **3.4×** | **1.4×** | **1.5×** | **1.3×** |
| 1000 | **3.3×** | **2.9×** | **1.7×** | **1.5×** |
| 2000 | **6.8×** | **5.5×** | **2.7×** | **1.6×** |

Below B ≈ 100 launch overhead dominates and the CPU stream wins at every k.
Above ≈ 500 GPU Jacobi pulls ahead and the gap widens with B. The sweet spot is
batched semiempirical SCF (mlxmolkit's RM1/AM1, xTB GFN0/1/2 — k = 5..32,
B = hundreds to thousands).

### SP2 purification vs dense `eigh`

The published crossover for GPU SP2 vs LAPACK is N ≈ 1000–2000. Measured here:

| N | n_occ | `eigh` (ms) | `sp2_purify` (ms) | speedup |
|---:|---:|---:|---:|---:|
| 10 | 2 | 0.21 | 7.04 | 0.03× |
| 50 | 12 | 0.16 | 6.10 | 0.03× |
| 200 | 50 | 2.12 | 17.23 | 0.12× |
| 1000 | 250 | 83.69 | 33.73 | **2.48×** |

Below ~500 basis functions `eigh` wins decisively — per-launch overhead
dominates the tiny matmuls. Above ~1000, SP2's matmul-only inner loop pulls
ahead. Use SP2 when N is large, or when an eigendecomposition is otherwise
unavailable.

### `syrk` — symmetric rank-k update

**M4 Pro, float32.** MLX dispatches `X @ X.T` to the same general GEMM as
`X @ Y` and takes no symmetry saving (bf16, 8192²: 151.2 ms vs 149.4 ms).
Blocking into `k` row-blocks costs `(1 + 1/k)/2` of the flops:

| shape | dense GEMM | **syrk** | speedup | blocks |
|:---|---:|---:|---:|---:|
| (2048, 4096) | 5.57 ms | 4.48 ms | 1.24× | 2 |
| (4096, 4096) | 21.51 ms | 14.93 ms | 1.44× | 4 |
| (8192, 4096) | 86.03 ms | 54.67 ms | 1.57× | 8 |
| (8192, 8192) | 208.31 ms | 123.79 ms | **1.68×** | 8 |

bfloat16 is slightly better (1.72× at 8192²). Gains need `M ≥ MIN_DIM` (2048)
**and** contraction `≥ MIN_CONTRACT` (1024); thin-K blocks *lose* — 0.65–0.80×
at K = 256.

Applied to both symmetric matmuls of Newton–Schulz in `optimizers.Muon`, this is
**1.14× end-to-end at 2048² and 1.35× at 8192²** — only 2 of the 3 matmuls per
step have symmetric outputs, so the per-matmul gain is diluted.

This is the CPU-free equivalent of the CUDA kernel in
[flash-muon](https://github.com/nil0x9/flash-muon), which skips lower-triangular
GEMM tiles inside a fused kernel; the idea is due to Laker Newhouse et al. A
hand-written `mx.fast.metal_kernel` SYRK could add at most ~1.15× on top, since
it would have to out-perform `steel_gemm` — already ~78% of the M4 Pro's fp32
peak. That is why there is no custom kernel here.

### Sparse matmul (CSR × dense)

One Metal thread per output element; scales with `nnz`, not `M × K`.

| (M, K, N) | density | nnz | dense matmul | **csr_matmul** | speedup |
|:---|:---:|---:|---:|---:|---:|
| (1000, 2048, 64) | 2.0% | 41k | 1.5 ms | **0.1 ms** | **27×** |
| (1000, 8192, 64) | 1.0% | 82k | 8.8 ms | **0.1 ms** | **167×** |
| (5000, 16384, 64) | 0.5% | 409k | 65 ms | **0.1 ms** | **535×** |
| (10000, 32768, 128) | 0.2% | 655k | 219 ms | **0.4 ms** | **622×** |

Density is the whole story. Writing `A @ B` dense gets Metal's optimized GEMM
but does every zero multiply; the CSR path skips them. Worth it for graph
Laplacians, GNN message passing and one-hot feature matrices — not for
dense-ish data.

---

## decomposition

### PCA vs sklearn

| Matrix shape | k | sklearn full | sklearn randomized | **mlx_addons PCA** |
|:---|---:|---:|---:|---:|
| (633, 128) | 32 | 13 ms | 371 ms | **8 ms** |
| (2000, 512) | 32 | 137 ms | 3.7 s | **18 ms** |
| (5000, 1024) | 64 | 664 ms | 7.4 s | **48 ms** |
| (10000, 2048) | 32 | 4.0 s | 6.8 s | **85 ms** |

On real fingerprint data — **ChemeleonSMD, 35633 × 2048 float32**:

| PCA dim | sklearn PCA | **mlx_addons PCA** | speedup |
|---:|---:|---:|:---:|
| 64 | 9.4 s | **464 ms** | **20×** |
| 128 | 9.7 s | **651 ms** | **15×** |
| 192 | 10.1 s | **893 ms** | **11×** |

### Nyström and KernelPCA

Kernel matrix construction (RBF / poly / linear / sigmoid) is one `X @ Y.T` plus
elementwise ops on Metal; the eigendecomposition of the small (m × m) or (n × n)
kernel matrix runs on the MLX CPU stream via `mx.linalg.eigh`.

| Method | shape | sklearn | **mlx_addons** | speedup |
|:---|:---|---:|---:|:---:|
| Nystroem | n=1000, d=20, m=100 | 233 ms | **2 ms** | **109×** |
| Nystroem | n=5000, d=50, m=300 | 332 ms | **6 ms** | **54×** |
| Nystroem | n=10000, d=100, m=500 | 388 ms | **14 ms** | **27×** |
| KernelPCA | n=500, d=10, k=20 | 310 ms | **20 ms** | **16×** |
| KernelPCA | n=1500, d=30, k=40 | 505 ms | **134 ms** | **3.8×** |
| KernelPCA | n=3000, d=50, k=60 | 1.4 s | **693 ms** | **2.0×** |

### Random projection (Johnson–Lindenstrauss)

One Metal matmul. `SparseRandomProjection` can keep its matrix in CSR
(`store_sparse=True`) for downstream GNN-shape SpMM, but the dense path is
faster at RP-typical shapes (small k, large n).

| shape | k | sklearn Gaussian | **ours** | speedup |
|:---|---:|---:|---:|---:|
| n=5000, d=2048 | 128 | 17 ms | **8 ms** | **2.2×** |
| n=10000, d=4096 | 128 | 56 ms | **12 ms** | **4.6×** |
| n=1000, d=16384 | 256 | 98 ms | **32 ms** | **3.1×** |

### EnsembleRandomProjection — accuracy, not speed

The only component here that changes *accuracy*. MoleculeACE, ChemeleonSMD v5
fingerprints → 128-d → TabICL-MLX, first 10 targets, mean RMSE:

| Feature transform | Mean RMSE | Δ vs PCA |
|:---|---:|---:|
| PCA (single) | 0.6281 | — |
| SparseRP × 5 (seeds averaged) | 0.6239 | −0.0042 |
| GaussianRP × 5 | 0.6241 | −0.0040 |
| **PCA + 2 SRP + 2 GRP (default recipe)** | **0.6215** | **−0.0066** |

Why it works: PCA captures high-variance directions; random projections preserve
distances uniformly (JL lemma); averaging cancels per-basis variance. PCA wins
alone on large, well-conditioned targets (CHEMBL204, 214); RP ensembles win on
small, ill-conditioned ones (CHEMBL1871 −0.028, CHEMBL1862 −0.034). The mix
captures both sides. Reproduce with
[`benchmarks/bench_ensemble_rp.py`](../benchmarks/bench_ensemble_rp.py).

---

## cluster

### KMeans vs sklearn

| Shape | sklearn | **mlx_addons** | speedup |
|:---|---:|---:|:---:|
| n=1000, d=16, k=8 | 15 ms | 25 ms | 0.6× |
| n=5000, d=32, k=16 | 42 ms | 36 ms | 1.2× |
| n=10000, d=64, k=32 | 351 ms | 79 ms | **4.4×** |
| n=50000, d=64, k=32 | 1.2 s | 133 ms | **8.8×** |
| n=100000, d=128, k=64 | 7.4 s | 465 ms | **16×** |

**Below n ≈ 5000 sklearn wins.** The GPU path only pays off once the matmul is
large enough to hide the launch.

---

## ensemble

### `ExtraTreesRegressorMLXCSR` vs sklearn

Depth 10, sklearn single-threaded, ExtraTrees regressor:

| n | p | T | MLX | sklearn | ratio | MLX R² | sklearn R² |
|---:|---:|---:|---:|---:|:---:|---:|---:|
| 3,000 | 10 | 100 | 0.15 s | 0.15 s | 0.99× | +0.9638 | +0.9668 |
| 20,000 | 20 | 100 | **0.29 s** | 1.32 s | **4.5×** | — | — |
| 100,000 | 30 | 100 | **3.32 s** | 9.02 s | **2.7×** | +0.9422 | +0.9412 |
| 200,000 | 30 | 100 | **7.85 s** | 21.45 s | **2.7×** | — | — |
| 100,000 | 30 | 300 | **9.76 s** | 28.22 s | **2.9×** | +0.9451 | +0.9406 |

**Faster at every size ≥ 20k, level at 3k**, and 30× faster than the padded
level-wise design it replaces.

### Why the dense index matrix loses

Padding waste — index-matrix cells touched vs real rows, depth 10:

| Forest | Serial | Batched |
|---|---:|---:|
| T=1 | 12.1× | — |
| T=50 | 13.4× | **41.3×** |
| T=200 | 12.6× | **39.5×** |

Batching the forest makes it *worse*, because `L` becomes the forest-wide max
child size. Two intuitive fixes were tried first and both failed:

* **Removing the per-level host syncs** (~1000 → 10 for T=50, d=10): **2–3×
  slower.** The syncs were never the bottleneck.
* **Putting trees on the leading axis:** 2–3× slower again, per the waste above.

The dense `(m, L, D)` gather was the cost all along.

### Reproducibility

Statistically reproducible, **not bit-reproducible**. Scatter-add with duplicate
indices has no fixed accumulation order on Metal. Over five identical runs:

| | value |
|---|---:|
| median per-row difference | 6e-8 |
| max per-row difference | 3.6e-2, on 6–7 rows in 1000 |
| R² stability | 6 decimals |

Rounding occasionally flips a near-tie split and those rows land in a different
leaf. Anything needing bit-exact reruns must order the reductions
deterministically.

---

## neighbors

### Gaussian KDE bootstrap — sklearn CPU vs MLX Apple GPU

100 tickers, 100 bootstraps, grid = 5000:

| samples | sklearn CPU | MLX (Apple GPU) | speedup | full `grid×N` matrix | tiled peak (measured) |
|---:|---:|---:|:---:|---:|---:|
| 10K | 32.3 s | **1.55 s** | **21×** | 200 MB | 269 MB |
| 50K | 225.6 s | **7.69 s** | **29×** | 1000 MB | 269 MB |
| 100K | 529.3 s | **15.27 s** | **35×** | 2000 MB | 269 MB |
| 250K | — | — | — | 5000 MB | **271 MB** |

`full grid×N matrix` is the float32 kernel matrix the naive or GPU-library path
materialises; its measured peak is ~2× that, because the matrix **and** its
`exp()` are live at once (2000 MB at 50K), and it OOMs past a few hundred K. The
tiled path's peak is flat in `N`.

See [`benchmarks/bench_kde_stylized_facts.py`](../benchmarks/bench_kde_stylized_facts.py)
— an MLX port of the
[GPU-Quant-Finance KDE stylized-facts demo](https://github.com/will-hill/GPU-Quant-Finance)
that swaps NVIDIA cuML for the Apple GPU.

---

## recurrent

### `fused_bilstm` — one bidirectional layer

`python benchmarks/bench_fused_bilstm.py`. Wall time per call in ms: the fastest call,
then the median in brackets. MLX 0.32.5, PyTorch 2.12, macOS 27.2. fwd+bwd is the
gradient with respect to the weights. "2× `fused_lstm`" is one call per direction.

**Measured on a shared GPU.** Another PyTorch training job was running throughout. The
versions took turns in short bursts, so it slowed all of them, but the absolute times are
not those of an idle machine, and ratios move by a few tenths between runs.

| B | T | IN | H | pass | mlx.nn.LSTM | PyTorch MPS | 2× `fused_lstm` | `fused_bilstm` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 32 | 64 | 128 | fwd | 3.56 (3.96) | 1.34 (1.77) | 0.92 (1.12) | **0.43** (0.51) |
| 1 | 32 | 64 | 128 | fwd+bwd | 12.82 (14.13) | 4.12 (5.11) | 1.79 (1.94) | **0.91** (1.03) |
| 64 | 32 | 64 | 128 | fwd | 3.25 (3.57) | 1.23 (1.46) | 0.98 (1.17) | **0.41** (0.55) |
| 64 | 32 | 64 | 128 | fwd+bwd | 13.61 (17.32) | 3.98 (4.74) | 2.24 (2.39) | **1.15** (1.22) |
| 512 | 32 | 64 | 128 | fwd | 3.86 (9.89) | 3.41 (5.48) | 1.88 (2.56) | **1.30** (1.68) |
| 512 | 32 | 64 | 128 | fwd+bwd | 59.35 (72.36) | 11.36 (12.94) | 6.76 (7.62) | **4.36** (4.79) |
| 4096 | 32 | 64 | 128 | fwd | 16.13 (18.65) | 21.18 (26.75) | 12.77 (15.27) | **10.24** (11.55) |
| 4096 | 32 | 64 | 128 | fwd+bwd | 271.70 (303.30) | 58.33 (62.98) | 54.26 (64.31) | **32.23** (37.18) |
| 512 | 32 | 256 | 128 | fwd | 7.49 (9.04) | 4.90 (5.66) | 3.41 (3.88) | **2.06** (2.22) |
| 512 | 32 | 256 | 128 | fwd+bwd | 52.43 (72.91) | 12.46 (14.39) | 13.28 (15.61) | **5.73** (7.25) |
| 32 | 64 | 128 | 64 | fwd | 12.43 (15.44) | 3.23 (4.22) | 1.24 (1.38) | **0.46** (0.57) |
| 32 | 64 | 128 | 64 | fwd+bwd | 54.60 (85.61) | 10.35 (13.26) | 2.68 (3.02) | **1.28** (1.48) |
| 512 | 64 | 128 | 64 | fwd | 13.56 (16.08) | 5.35 (6.58) | 2.33 (2.49) | **1.29** (1.37) |
| 512 | 64 | 128 | 64 | fwd+bwd | 103.76 (129.48) | 15.19 (15.99) | 8.50 (9.41) | **3.90** (4.12) |
| 8 | 128 | 64 | 256 | fwd | 22.25 (30.60) | 4.98 (7.25) | — | **3.07** (3.19) |
| 8 | 128 | 64 | 256 | fwd+bwd | 114.87 (172.30) | 17.93 (21.55) | — | **8.09** (8.56) |
| 64 | 128 | 64 | 256 | fwd | 27.11 (33.17) | 7.09 (8.04) | — | **3.37** (3.48) |
| 64 | 128 | 64 | 256 | fwd+bwd | 234.58 (254.26) | 27.66 (30.61) | — | **10.35** (11.67) |
| 8 | 32 | 64 | 384 | fwd | 5.95 (7.81) | 2.08 (2.67) | — | **1.40** (1.90) |
| 8 | 32 | 64 | 384 | fwd+bwd | 24.48 (28.25) | 5.67 (7.07) | — | **3.01** (3.70) |
| 64 | 32 | 64 | 384 | fwd | 5.73 (8.93) | 2.81 (3.49) | — | **2.12** (2.49) |
| 64 | 32 | 64 | 384 | fwd+bwd | 34.24 (45.84) | 9.59 (12.59) | — | **6.06** (7.29) |
| 8 | 32 | 64 | 512 | fwd | 6.19 (8.85) | 2.88 (3.42) | — | **1.66** (2.46) |
| 8 | 32 | 64 | 512 | fwd+bwd | 23.95 (31.14) | 6.36 (7.72) | — | **3.67** (4.21) |
| 64 | 32 | 64 | 512 | fwd | 6.99 (9.08) | 3.62 (4.41) | — | **2.66** (3.20) |
| 64 | 32 | 64 | 512 | fwd+bwd | 43.25 (51.46) | 11.29 (13.25) | — | **7.48** (8.47) |
| 256 | 32 | 64 | 512 | fwd | 10.47 (14.35) | 9.48 (11.06) | — | **6.44** (9.63) |
| 256 | 32 | 64 | 512 | fwd+bwd | 87.79 (115.92) | 29.34 (37.35) | — | **21.44** (26.71) |
| 8 | 32 | 64 | 1024 | fwd | 9.30 (12.95) | 6.95 (8.55) | — | **3.40** (4.45) |
| 8 | 32 | 64 | 1024 | fwd+bwd | 37.78 (51.49) | 11.61 (16.29) | — | **7.03** (8.31) |
| 64 | 32 | 64 | 1024 | fwd | 9.06 (13.45) | 7.37 (9.89) | — | **5.57** (7.30) |
| 64 | 32 | 64 | 1024 | fwd+bwd | 69.18 (80.31) | 26.47 (40.40) | — | **19.38** (25.97) |

— : `fused_lstm` needs more than the 32 KB threadgroup memory limit at these sizes.
`fused_bilstm` passes the state between steps through device memory instead.

**Two kernels, chosen by hidden size.** Below H = 384 (`STEP_H`) the whole recurrence is one
launch. Each threadgroup then reads all the recurrent weights of its direction for only 8
sequences, 4 MB per step at H = 512, which is why that kernel alone lost to PyTorch there. From H = 384 up there is
one launch per time step instead: every step is spread over the whole GPU and 16 sequences share
each read. MPSGraph uses three launches per step and per direction.

**Where the margin is thin.** Large hidden sizes on a busy GPU. With one launch per step, other
work can cut in between steps, so the median suffers more than the fastest call. In repeated
runs, H = 1024, B = 64 forward ranged from 0.96× to 1.37× PyTorch on the fastest call and
from 0.78× to 1.35× on the median.

**Why training gains more on the second layer** (IN = 256): `fused_lstm` folds the input
projection into the time loop in 8-row tiles and runs its forward pass again inside the
VJP. `fused_bilstm` does one full-size GEMM and reuses the first pass's states.
