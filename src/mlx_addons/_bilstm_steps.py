"""BiLSTM with one Metal launch per time step, for large hidden sizes (used by ``fused_bilstm``).

The one-launch kernel in ``fused_bilstm`` gives each threadgroup 8 sequences for the whole
recurrence. With H=512 each group re-reads 4 MB of weights per step for its 8 sequences, and
there are only B/4 groups to fill the GPU. Here each step is spread over the whole GPU and
16 sequences share every read of the weights. The matrix multiply, the gates and both
directions still go in the same launch, where MPSGraph uses six.

Data is in *step order*, [D, step, B, ...]: direction 0 takes step s at time s, direction 1
at time T-1-s, so the weight gradients are GEMMs on contiguous memory.
"""
from __future__ import annotations

import mlx.core as mx

_KCACHE: dict = {}
_HEADER = "#include <metal_simdgroup_matrix>\n#include <metal_math>\n"
# MLX's split-K GEMM is fast for small outputs summed over many rows, but it is only used
# for unbatched products. Up to this 4H x N, one GEMM per direction beats a batched one.
_SPLIT_GEMM = 1 << 17

# Gates from the 8x8 blocks S[0..3], then the new cell state and output, for hidden unit h of row r.
_GATES = """
          const float ig=1/(1+metal::exp(-S[l])), fg=1/(1+metal::exp(-S[64+l]));
          const float gv=metal::precise::tanh(S[128+l]), og=1/(1+metal::exp(-S[192+l])); (void)fg;"""
_SAVE_GATES = "out_g[q]=ig; out_g[q+H]=fg; out_g[q+2*H]=gv; out_g[q+3*H]=og;"
# Gradient of the loss with respect to z, from dh (gradient of h) and dcn (dL/dc from the later step).
_GATE_GRADS = """
        const float ig=g[q], fg=g[q+H], gv=g[q+2*H], og=g[q+3*H], tc=metal::precise::tanh(c);
        const float dc=dh*og*(1-tc*tc)+dcn;
        const float di=dc*gv*ig*(1-ig), df=dc*cp*fg*(1-fg), dg=dc*ig*(1-gv*gv), dO=dh*tc*og*(1-og);"""


# Matrices are named variables (C00, C01, ...): arrays of them indexed in loops spill to memory.

def _each(template, *ranges):
    out = [template]
    for name, n in ranges:
        out = [t.replace(name, str(i)) for t in out for i in range(n)]
    return " ".join(out)


def _fwd_src(B, T, H, D, M, first, train):
    mg = ("$m", M), ("$g", 4)
    recur = "" if first else f"""
    const device float* w=WhP+(size_t)d*H*H4+(size_t)(n/8)*H*32;
    const device float* a=h_prev+(size_t)(d*B+r0)*H;
    for (int k=0;k<H;k+=8,w+=256,a+=8) {{
      simdgroup_matrix<float,8,8> W0, W1, W2, W3;
      {_each("simdgroup_load(W$g, w+64*$g, 8);", mg[1])}
      {_each("simdgroup_matrix<float,8,8> A$m; simdgroup_load(A$m, a+8*$m*H, H);", mg[0])}
      {_each("simdgroup_multiply_accumulate(C$m$g, A$m, W$g, C$m$g);", *mg)}
    }}"""
    rows = _each(f"""{{
      {_each("simdgroup_store(C$m$g, S+64*$g, 8);", mg[1])}
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int e=0;e<2;++e) {{
        const int l=lane+32*e;
        const size_t row=(size_t)d*B+r0+8*$m+l/8, o=row*H+n+l%8, q=row*H4+n+l%8; (void)q;{_GATES}
        const float c={"ig*gv" if first else "fg*c_prev[o]+ig*gv"};
        out_c[o]=c; out_h[o]=og*metal::precise::tanh(c); {_SAVE_GATES if train else ""}
      }}
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}""", mg[0])
    return f"""
    constexpr int H={H}, H4={4 * H}, B={B}, T={T}, NR={B // (8 * M)};
    const int lane=int(thread_index_in_simdgroup), id=int(threadgroup_position_in_grid.x);
    const int n=(id%(H/8))*8, r0=(id/(H/8))%NR*{8 * M}, d=id/(H/8*NR);
    threadgroup float S[256];
    const device float* z0=z+(((size_t)d*T+s)*B+r0)*H4+n;
    {_each("simdgroup_matrix<float,8,8> C$m$g; simdgroup_load(C$m$g, z0+8*$m*H4+$g*H, H4);", *mg)}
    {recur}
    {rows}
    """


def _bwd_src(B, T, H, D, M, N, last, first):
    # Four simdgroups, one per gate, each multiply their quarter of dz by Wh for the same
    # M x N blocks of dh; their sum gives dh, and simdgroup j < N finishes column block j.
    mj = ("$m", M), ("$j", N)
    recur = "" if last else f"""{{
      {_each("simdgroup_matrix<float,8,8> C$m$j=simdgroup_matrix<float,8,8>(0);", *mj)}
      const device float* w=WhP+(size_t)d*H*H4+((size_t)(n0/8)*H4+(size_t)sg*H*N)*8;
      const device float* a=dz_next+(size_t)(d*B+r0)*H4+sg*H;
      for (int k=0;k<H;k+=8,w+=64*N,a+=8) {{
        {_each("simdgroup_matrix<float,8,8> W$j; simdgroup_load(W$j, w+64*$j, 8);", mj[1])}
        {_each("simdgroup_matrix<float,8,8> A$m; simdgroup_load(A$m, a+8*$m*H4, H4);", mj[0])}
        {_each("simdgroup_multiply_accumulate(C$m$j, A$m, W$j, C$m$j);", *mj)}
      }}
      {_each("simdgroup_store(C$m$j, P[sg]+64*(N*$m+$j), 8);", *mj)}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
    return f"""
    constexpr int H={H}, H4={4 * H}, B={B}, T={T}, D={D}, M={M}, N={N}, NR={B // (8 * M)}, NC={H // (8 * N)};
    const int lane=int(thread_index_in_simdgroup), sg=int(simdgroup_index_in_threadgroup);
    const int id=int(threadgroup_position_in_grid.x), n0=(id%NC)*8*N, r0=(id/NC)%NR*8*M, d=id/(NC*NR);
    const int t=d?T-1-int(s):int(s);
    threadgroup float P[4][{64 * M * N}]; (void)P;
    {recur}
    if (sg<N) for (int m=0;m<M;++m) for (int e=0;e<2;++e) {{
      const int l=lane+32*e, b=r0+8*m+l/8, h=n0+8*sg+l%8, i=64*(N*m+sg)+l; (void)i;
      const size_t o=((size_t)d*B+b)*H+h, q=((size_t)d*B+b)*H4+h;
      const float c=cell[o], cp={"0" if first else "c_prev[o]"}, dcn={"0" if last else "dc_next[o]"};
      const float dh=dh_seq[(((size_t)b*T+t)*D+d)*H+h]{"" if last else "+P[0][i]+P[1][i]+P[2][i]+P[3][i]"};{_GATE_GRADS}
      out_dc[o]=dc*fg; out_dz[q]=di; out_dz[q+H]=df; out_dz[q+2*H]=dg; out_dz[q+3*H]=dO;
    }}
    """


def _launch(source, key, inputs, outputs, groups, NSG):
    """Run the kernel ``source(*key)``, building it once per key. ``outputs`` maps names to shapes."""
    kernel = _KCACHE.get((source, key))
    if kernel is None:
        kernel = _KCACHE[(source, key)] = mx.fast.metal_kernel(
            name="bilstm_step" + source.__name__ + "_" + "_".join(str(int(k)) for k in key),
            input_names=list(inputs), output_names=list(outputs), header=_HEADER, source=source(*key))
    return kernel(inputs=list(inputs.values()), output_shapes=list(outputs.values()),
                  output_dtypes=[mx.float32] * len(outputs), grid=(groups * NSG * 32, 1, 1), threadgroup=(NSG * 32, 1, 1))


def _row_blocks(B):
    return 2 if B % 16 == 0 else 1   # sequences per launch group / 8; 4 was no faster


def _time_order(steps):   # [D, step, B, H] -> [B, time, D*H]
    directions = [steps[0]] if steps.shape[0] == 1 else [steps[0], steps[1, ::-1]]
    return mx.swapaxes(mx.concatenate(directions, axis=-1), 0, 1)


def _forward(z, Wh, train):
    """Per-step lists of states and cells (and gates when training), each [D, B, ...]."""
    D, T, B, H4 = z.shape
    H, M = H4 // 4, _row_blocks(B)
    # [D, hidden block, state block, gate, 8, 8]: each simdgroup reads one contiguous run.
    packed = mx.contiguous(mx.swapaxes(Wh, 1, 2).reshape(D, H // 8, 8, 4, H // 8, 8).transpose(0, 4, 1, 3, 2, 5))
    outputs = {"out_h": (D, B, H), "out_c": (D, B, H)}
    if train:
        outputs["out_g"] = (D, B, H4)
    steps = []
    for s in range(T):
        inputs = {"z": z, "s": mx.array(s, dtype=mx.int32)}
        if s:
            inputs.update(h_prev=steps[-1][0], c_prev=steps[-1][1], WhP=packed)
        steps.append(_launch(_fwd_src, (B, T, H, D, M, s == 0, train), inputs, outputs, D * B // (8 * M) * H // 8, 1))
    return [list(part) for part in zip(*steps)]


def _backward(dh, cells, gates, Wh):
    """Per-step list of dL/dz."""
    T, (D, B, H4) = len(cells), gates[0].shape
    H, M = H4 // 4, _row_blocks(B)
    N = next(n for n in (4, 2, 1) if H // 8 % n == 0)
    packed = mx.contiguous(Wh.reshape(D, H4 // 8, 8, H // (8 * N), N, 8).transpose(0, 3, 1, 4, 2, 5))
    dz, dc = [None] * T, None
    for s in reversed(range(T)):
        inputs = {"dh_seq": dh, "s": mx.array(s, dtype=mx.int32), "cell": cells[s], "g": gates[s]}
        if s:
            inputs["c_prev"] = cells[s - 1]
        if s < T - 1:
            inputs.update(dz_next=dz[s + 1], dc_next=dc, WhP=packed)
        dz[s], dc = _launch(_bwd_src, (B, T, H, D, M, N, s == T - 1, s == 0), inputs,
                            {"out_dz": (D, B, H4), "out_dc": (D, B, H)}, D * B // (8 * M) * H // (8 * N), 4)
    return dz


def _outer(dz, v):
    """dz^T v per direction: [D, rows, 4H], [D, rows, N] -> [D, 4H, N]."""
    if dz.shape[2] * v.shape[2] > _SPLIT_GEMM:
        return mx.swapaxes(dz, 1, 2) @ v
    return mx.stack([dz[d].T @ v[d] for d in range(dz.shape[0])])


@mx.custom_function
def _project(steps, Wx, bias):
    return mx.addmm(bias[:, None], steps, mx.swapaxes(Wx, 1, 2))


@_project.vjp
def _project_vjp(primals, dz, _):
    steps, Wx, _ = primals
    return dz @ Wx, _outer(dz, steps), dz.sum(axis=1)


@mx.custom_function
def _recurrence(z, Wh):
    states, cells, gates = _forward(z, Wh, True)
    return (_time_order(mx.stack(states, axis=1)), *states, *cells, *gates)


@_recurrence.vjp
def _recurrence_vjp(primals, cotangents, outputs):
    z, Wh = primals
    D, T, B, H4 = z.shape
    states, cells, gates = (list(outputs[1 + i * T:1 + (i + 1) * T]) for i in range(3))
    dz = mx.stack(_backward(mx.contiguous(cotangents[0]), cells, gates, Wh), axis=1)
    if T == 1:
        return dz, mx.zeros_like(Wh)
    # Each step's gradient times the state it started from.
    return dz, _outer(dz[:, 1:].reshape(D, -1, H4), mx.concatenate(states[:-1], axis=1))


def bilstm_steps(x, Wx, Wh, bias, train):
    """Same contract as ``fused_bilstm``; the batch must be a multiple of 8."""
    B, T, IN = x.shape
    D, H4, _ = Wh.shape
    x = mx.swapaxes(x, 0, 1)
    steps = mx.stack([x, x[::-1]][:D]).reshape(D, T * B, IN)
    z = _project(steps, Wx, bias).reshape(D, T, B, H4)
    return _recurrence(z, Wh)[0] if train else _time_order(mx.stack(_forward(z, Wh, False)[0], axis=1))
