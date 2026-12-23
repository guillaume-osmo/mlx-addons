"""Bidirectional LSTM with both directions of the whole recurrence in ONE Metal launch.

From hidden size ``STEP_H`` up, ``_bilstm_steps`` takes over with one launch per time step.

    z = x @ Wx.T + b        one GEMM for every time step and both directions
    recurrence(z, Wh)       one launch: threadgroup = 8 sequences x 1 direction

MPSGraph (what PyTorch uses on MPS) starts from the same single input GEMM, but then
issues three serial launches per time step and runs the directions one after the other.
Compared with ``fused_rnn``, which is single-direction:

* the input projection is outside the time loop, so it runs as a full-size GEMM;
* one threadgroup barrier per forward step instead of three (gates stay in registers);
* recurrent weights are packed as contiguous 8x8 blocks in the order they are read;
* the VJP reuses the forward pass's cell states and gates instead of recomputing them.

Conventions: float32, gate order i,f,g,o (MLX and PyTorch), zero initial state, hidden
size a multiple of 8. Sequences are not masked: with right-padded input the backward
direction starts inside the padding, as ``torch.nn.LSTM`` does without packing.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from ._bilstm_steps import bilstm_steps

__all__ = ["fused_bilstm", "fused_bilstm_sequence", "BiLSTM"]

_KCACHE: dict = {}
_HEADER = "#include <metal_simdgroup_matrix>\n#include <metal_math>\n"
_TG_BYTES = 32768      # threadgroup memory limit on Apple GPUs
_MAX_SIMDGROUPS = 32   # 1024 threads per threadgroup
# From here up, one launch per step is faster (M3 Max, T=32, B = 8, 64, 256, 512; forward at
# B=256 is a tie). At 256 one launch for the sequence is faster in most cases, at 320 it is mixed.
STEP_H = 384


def _layout(H: int, shared: int, scratch):
    """Simdgroups per threadgroup, and whether the state passed between steps goes
    through device memory because it does not fit in threadgroup memory.

    Each simdgroup owns H/8/NSG column blocks. ``shared`` is the state's size in bytes,
    ``scratch(n)`` the total for n simdgroups' private buffers.
    """
    blocks = H // 8
    counts = [n for n in range(min(_MAX_SIMDGROUPS, blocks), 0, -1) if blocks % n == 0]
    # Prefer threadgroup memory, unless it would leave room for very few simdgroups.
    for budget, device, least in ((_TG_BYTES - shared, False, min(counts[0], 8)), (_TG_BYTES, True, 1)):
        for n in counts:
            if n >= least and scratch(n) <= budget:
                return n, device
    raise ValueError(f"hidden size {H} is too large for the fused BiLSTM kernel")


def _fwd_src(B, T, H, D, NSG, device, train):
    save = "out_c[o]=c; out_g[q]=ig; out_g[q+H]=fg; out_g[q+2*H]=gv; out_g[q+3*H]=og;" if train else ""
    if device:
        state, load, keep, flag = "", "out_h+((size_t)b0*T+tp)*D*H+d*H+k, (ulong)T*D*H", "", "mem_device"
    else:
        state, load, keep, flag = "threadgroup float hs[2][8*H];", "hs[s&1]+k, H", "hs[1-(s&1)][r*H+h]=y;", "mem_threadgroup"
    return f"""
    constexpr int H={H}, H4={4 * H}, T={T}, D={D}, NSG={NSG}, NB={H // 8 // NSG};
    const int lane=int(thread_index_in_simdgroup), sg=int(simdgroup_index_in_threadgroup);
    const int tg=int(threadgroup_position_in_grid.x), d=tg%D, b0=(tg/D)*8;
    {state}
    threadgroup float scratch[NSG][256];
    threadgroup float* S=scratch[sg];
    float cell[2*NB]; for (int i=0;i<2*NB;++i) cell[i]=0;
    const device float* W=WhP+d*H*H4;
    for (int s=0;s<T;++s) {{
      const int t=d?T-1-s:s, tp=d?t+1:t-1; (void)tp;   // direction 1 walks time backwards
      for (int nb=0;nb<NB;++nb) {{
        const int n=(sg+nb*NSG)*8;                     // this block's first hidden unit
        simdgroup_matrix<float,8,8> C[4], A, Wg;
        for (int g=0;g<4;++g) simdgroup_load(C[g], z+((size_t)b0*T+t)*D*H4+d*H4+g*H+n, (ulong)T*D*H4);
        if (s>0) for (int k=0;k<H;k+=8) {{
          const device float* w=W+(n*H/64+k/8)*256;
          simdgroup_load(A, {load});
          for (int g=0;g<4;++g) {{ simdgroup_load(Wg, w+64*g, 8); simdgroup_multiply_accumulate(C[g], A, Wg, C[g]); }}
        }}
        for (int g=0;g<4;++g) simdgroup_store(C[g], S+64*g, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e=0;e<2;++e) {{                         // 32 lanes x 2 = the 8x8 block
          const int l=lane+32*e, r=l/8, h=n+l%8;
          const float ig=1/(1+metal::exp(-S[l])), fg=1/(1+metal::exp(-S[64+l]));
          const float gv=metal::precise::tanh(S[128+l]), og=1/(1+metal::exp(-S[192+l]));
          const float c=fg*cell[nb*2+e]+ig*gv, y=og*metal::precise::tanh(c);
          const size_t row=(size_t)(b0+r)*T+t, o=row*D*H+d*H+h, q=row*D*H4+d*H4+h; (void)q;
          cell[nb*2+e]=c; out_h[o]=y; {keep} {save}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }}
      threadgroup_barrier(mem_flags::{flag});
    }}
    """


def _bwd_src(B, T, H, D, NSG, device):
    if device:
        state, load, keep = "", "out_dz+((size_t)b0*T+tn)*D*H4+d*H4+k, (ulong)T*D*H4", ""
        flag, mid = "mem_device", "simdgroup_barrier"
    else:
        state, load = "threadgroup float dzs[8*H4];", "dzs+k, H4"
        keep = "const int j=r*H4+h; dzs[j]=di; dzs[j+H]=df; dzs[j+2*H]=dg; dzs[j+3*H]=dO;"
        flag, mid = "mem_threadgroup", "threadgroup_barrier"
    return f"""
    constexpr int H={H}, H4={4 * H}, T={T}, D={D}, NSG={NSG}, NB={H // 8 // NSG};
    const int lane=int(thread_index_in_simdgroup), sg=int(simdgroup_index_in_threadgroup);
    const int tg=int(threadgroup_position_in_grid.x), d=tg%D, b0=(tg/D)*8;
    {state}
    threadgroup float scratch[NSG][64*NB];
    threadgroup float* S=scratch[sg];                  // dL/dh arriving from the later step
    float dcn[2*NB]; for (int i=0;i<2*NB;++i) dcn[i]=0;
    const device float* W=WhP+d*H4*H;
    for (int s=T-1;s>=0;--s) {{
      const int t=d?T-1-s:s, tp=d?t+1:t-1, tn=d?t-1:t+1; (void)tn;
      if (s<T-1) {{
        for (int nb=0;nb<NB;++nb) {{
          const int n=(sg+nb*NSG)*8;
          simdgroup_matrix<float,8,8> C=simdgroup_matrix<float,8,8>(0), A, Wb;
          for (int k=0;k<H4;k+=8) {{
            simdgroup_load(Wb, W+(n*H4/64+k/8)*64, 8); simdgroup_load(A, {load});
            simdgroup_multiply_accumulate(C, A, Wb, C);
          }}
          simdgroup_store(C, S+64*nb, 8);
        }}
        {mid}(mem_flags::mem_threadgroup);
      }}
      for (int nb=0;nb<NB;++nb) for (int e=0;e<2;++e) {{
        const int n=(sg+nb*NSG)*8, l=lane+32*e, r=l/8, h=n+l%8;
        const size_t row=(size_t)(b0+r)*T, o=(row+t)*D*H+d*H+h, q=(row+t)*D*H4+d*H4+h;
        const float ig=g[q], fg=g[q+H], gv=g[q+2*H], og=g[q+3*H];
        const float c=c_seq[o], cp=s?c_seq[(row+tp)*D*H+d*H+h]:0, tc=metal::precise::tanh(c);
        const float dh=dh_seq[o]+(s<T-1?S[64*nb+l]:0), dc=dh*og*(1-tc*tc)+dcn[nb*2+e];
        const float di=dc*gv*ig*(1-ig), df=dc*cp*fg*(1-fg), dg=dc*ig*(1-gv*gv), dO=dh*tc*og*(1-og);
        dcn[nb*2+e]=dc*fg;
        out_dz[q]=di; out_dz[q+H]=df; out_dz[q+2*H]=dg; out_dz[q+3*H]=dO;
        {keep}
      }}
      threadgroup_barrier(mem_flags::{flag});
    }}
    """


def _launch(tag, key, source, inputs, outputs, shapes, B, D, NSG):
    if (tag,) + key not in _KCACHE:
        _KCACHE[(tag,) + key] = mx.fast.metal_kernel(
            name=f"fused_bilstm_{tag}_" + "_".join(str(int(k)) for k in key),
            input_names=list(inputs), output_names=outputs, header=_HEADER, source=source())
    return _KCACHE[(tag,) + key](
        inputs=list(inputs.values()), output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes),
        grid=(B // 8 * D * NSG * 32, 1, 1), threadgroup=(NSG * 32, 1, 1))


def _forward(z, Wh, train):
    B, T, D, H4 = z.shape
    H = H4 // 4
    NSG, device = _layout(H, shared=2 * 8 * H * 4, scratch=lambda n: 1024 * n)
    # [D, hidden block, state block, gate, 8, 8]: each simdgroup reads one contiguous run.
    packed = mx.contiguous(mx.swapaxes(Wh, 1, 2).reshape(D, H // 8, 8, 4, H // 8, 8).transpose(0, 4, 1, 3, 2, 5))
    names, shapes = ["out_h"], [(B, T, D * H)]
    if train:
        names, shapes = names + ["out_c", "out_g"], shapes + [(B, T, D * H), (B, T, D, H4)]
    return _launch("fwd", (B, T, H, D, NSG, device, train), lambda: _fwd_src(B, T, H, D, NSG, device, train),
                   {"z": z, "WhP": packed}, names, shapes, B, D, NSG)


def _backward(dh, c_seq, gates, Wh):
    B, T, D, H4 = gates.shape
    H = H4 // 4
    NSG, device = _layout(H, shared=8 * H4 * 4, scratch=lambda n: 32 * H)   # 256 bytes per column block
    packed = mx.contiguous(Wh.reshape(D, H4 // 8, 8, H // 8, 8).transpose(0, 3, 1, 2, 4))
    return _launch("bwd", (B, T, H, D, NSG, device), lambda: _bwd_src(B, T, H, D, NSG, device),
                   {"dh_seq": dh, "c_seq": c_seq, "g": gates, "WhP": packed}, ["out_dz"], [gates.shape], B, D, NSG)[0]


@mx.custom_function
def _recurrence(z, Wh):
    return tuple(_forward(z, Wh, True))   # h, plus the cell states and gates the VJP needs


@_recurrence.vjp
def _recurrence_vjp(primals, cotangents, outputs):
    z, Wh = primals
    h, c_seq, gates = outputs
    B, T, D, H4 = z.shape
    H = H4 // 4
    dz = _backward(cotangents[0], c_seq, gates, Wh)
    states = h.reshape(B, T, D, H)
    dWh = []
    for d in range(D):  # pair each step with the state it started from: t-1, or t+1 in reverse
        now, prev = (dz[:, 1:, d], states[:, :-1, d]) if d == 0 else (dz[:, :-1, d], states[:, 1:, d])
        dWh.append(now.reshape(-1, H4).T @ prev.reshape(-1, H))
    return dz, mx.stack(dWh)


def _apply(x, Wx, Wh, bias, train):
    B, T, IN = x.shape
    D, H4, H = Wh.shape
    if H % 8 or H4 != 4 * H or D not in (1, 2):
        raise ValueError(f"Wh must be [1 or 2, 4H, H] with H a multiple of 8, got {Wh.shape}")
    if any(a.dtype != mx.float32 for a in (x, Wx, Wh, bias)):
        raise ValueError("the fused BiLSTM kernel is float32 only")
    pad = -B % 8   # threadgroups take 8 sequences each
    if pad:
        x = mx.concatenate([x, mx.zeros((pad, T, IN), x.dtype)])
    if H >= STEP_H:
        h = bilstm_steps(x, Wx, Wh, bias, train)
    else:
        z = mx.addmm(bias.reshape(-1), x.reshape(-1, IN), Wx.reshape(D * H4, IN).T).reshape(B + pad, T, D, H4)
        h = (_recurrence(z, Wh) if train else _forward(z, Wh, False))[0]
    return h[:B] if pad else h


def fused_bilstm(x, Wx, Wh, bias):
    """Trainable BiLSTM layer. x:[B,T,IN]  Wx:[2,4H,IN]  Wh:[2,4H,H]  bias:[2,4H] -> [B,T,2H].

    Index 0 of each weight is the forward direction, index 1 the backward one, and the
    output concatenates them in that order. A leading size of 1 gives a one-way LSTM.
    """
    return _apply(x, Wx, Wh, bias, True)


def fused_bilstm_sequence(x, Wx, Wh, bias):
    """Forward only: same result as ``fused_bilstm``, but no gradient and less memory."""
    return _apply(x, Wx, Wh, bias, False)


class BiLSTM(nn.Module):
    """Stacked BiLSTM with dropout between layers, like ``torch.nn.LSTM(bidirectional=True)``.

    One bias per gate; PyTorch keeps two, so load ``bias_ih + bias_hh``. In ``eval()`` mode
    it uses the forward-only kernel, which cannot be differentiated.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        if hidden_size % 8:
            raise ValueError("hidden_size must be a multiple of 8")
        s, H4 = hidden_size ** -0.5, 4 * hidden_size
        sizes = [input_size] + [2 * hidden_size] * (num_layers - 1)
        self.Wx = [mx.random.uniform(-s, s, (2, H4, n)) for n in sizes]
        self.Wh = [mx.random.uniform(-s, s, (2, H4, hidden_size)) for _ in sizes]
        self.bias = [mx.random.uniform(-s, s, (2, H4)) for _ in sizes]
        self.dropout = nn.Dropout(dropout)

    def __call__(self, x):
        layer = fused_bilstm if self.training else fused_bilstm_sequence
        for i, (Wx, Wh, bias) in enumerate(zip(self.Wx, self.Wh, self.bias)):
            x = layer(self.dropout(x) if i else x, Wx, Wh, bias)
        return x
