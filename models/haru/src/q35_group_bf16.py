"""BF16 decode group: G consecutive Qwen3.5 layers in one four-core kernel, the layer weights read from the BF16
prefill kernel's banks (BANKS / KSTRIDE semantics of q35_group.py, but no MX codes or scales):

  gdn_layer / attn_layer  q35_step's BF16 four-core layer bodies (q35_layer_mc's layer kernels, P = 1), the row-split
                          projections taken from k_b<phase>_<bank> inputs; w_down / w_out / w_o are read from the
                          row-major banks too (each core slices its columns). Norms, conv_w, a_log, dt_bias stay in the
                          packs pf (f32) / pb (bf16), as in the MXFP8 group.

Inputs: x [1, 1, H], the packs, the bank inputs, cs [2, ROT/2], pn [3] int32, mask; outputs out, per GDN layer j its
recurrent state st<j> and conv state cq/ck/cv<j>, per attention layer j its kv<j>. Written as
<KP>_group<G>_<kinds>_bf16_kvc_c<LMAX>_npu<C> with a .layout file (members per pack).

Usage: MODEL=<hf dir> KVL=cell LMAX=16384 BC=256 CORES=4 WFMT=bf16 G=16 FIRST=0 \
       python q35_group_bf16.py <dir>
"""
import glob
import math
import os
import shutil
import sys

os.environ.setdefault("WFMT", "bf16")
os.environ.setdefault("LMAX", "16384")
os.environ.setdefault("BC", "256")

import numpy as np
import torch
from loguru import logger

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl.kernels.utils import silu_gate, silu_mul, sigmoid_mul
from axnn.dsl.kernels.utils.causal_conv import stateful_runtime_causal_depthwise_conv1d_silu
from axnn.dsl.kernels.utils.rope import rope
from axnn.dsl.kernels.qwen_gdn_utils import gdn_gate, l2norm_lastdim
import board_io
import q35_layer_mc as L
import q35_step as q

assert not L.MX and not L.MOE and L.P == 1
G = int(os.environ.get("G", 16))
FIRST = int(os.environ.get("FIRST", 0))
KINDS = ["gdn" if q.LAYERS[FIRST + j] == "linear_attention" else "attn" for j in range(G)]
CORES, H, EPS = L.CORES, L.H, L.EPS


def rmsnorm(x, weight, eps=EPS, r=None):
    """Qwen3_5RMSNorm: FP32 squares/reduction, normalized kept in FP32 through the weight
    multiply, then cast to BF16 (matches transformers' Qwen3_5RMSNorm)."""
    squared = ax.dsl.mul(x, x, output_dtype=ax.fp32)
    square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
    hidden = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    square_mean = ax.dsl.div(square_sum, hidden)
    epsilon = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)
    denominator = ax.dsl.sqrt(ax.dsl.add(square_mean, epsilon), output_dtype=ax.fp32)
    normalized = ax.dsl.div(x, denominator, output_dtype=ax.fp32)
    if r is None:
        return ax.dsl.mul(normalized, weight, output_dtype=ax.bf16)
    return ax.dsl.mul(normalized, weight, r=r)


def rmsnorm_gated(x, weight, eps=EPS):
    """Qwen3_5RMSNormGated: normalized value rounded to BF16 BEFORE the weight multiply, then
    the caller applies the SiLU gate (host behavior in Qwen3_5RMSNormGated.forward)."""
    xf = ax.dsl.cast(x, dtype=ax.fp32)
    squared = ax.dsl.mul(xf, xf, output_dtype=ax.fp32)
    square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
    hidden = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    square_mean = ax.dsl.div(square_sum, hidden)
    epsilon = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)
    denominator = ax.dsl.sqrt(ax.dsl.add(square_mean, epsilon), output_dtype=ax.fp32)
    normalized = ax.dsl.div(xf, denominator, output_dtype=ax.fp32)
    norm_bf = ax.dsl.cast(normalized, dtype=ax.bf16)
    return ax.dsl.mul(norm_bf, weight, output_dtype=ax.bf16)


def conv_silu_host(projected, weight, state_in, state_out, conv_size, name_prefix):
    """Causal depthwise conv1d with FP32 accumulation (host bf16 Conv1d accumulates in FP32),
    then BF16 output and SiLU, keeping the runtime checkpoint tap layout of q35_step."""
    batch, seq_len, channels = projected.shape
    state_len = conv_size - 1
    conv_input = ax.dsl.concat(ax.dsl.load(state_in), projected, dim=1)
    ax.dsl.store(conv_input[:, seq_len : seq_len + state_len, :], r=state_out)
    acc = None
    for window_offset in range(conv_size):
        source = conv_input[:, window_offset : window_offset + seq_len, :]
        checkpoint_offset = conv_size - 1 - window_offset
        tap = ax.dsl.load(weight[:, checkpoint_offset : checkpoint_offset + 1]).reshape(1, 1, channels)
        product = ax.dsl.mul(source, tap, output_dtype=ax.fp32)
        acc = product if acc is None else ax.dsl.add(acc, product, output_dtype=ax.fp32)
    conv_bf = ax.dsl.cast(acc, dtype=ax.bf16)
    return ax.dsl.silu(conv_bf, output_dtype=ax.bf16)


def l2norm_host(x, eps=1e-6):
    """Match transformers l2norm on BF16 tensors: BF16 square, FP32-accumulated sum rounded BF16,
    BF16 eps add / rsqrt, then BF16 multiply."""
    sq = ax.dsl.mul(x, x, output_dtype=ax.bf16)
    sq_sum_f = ax.dsl.sum(ax.dsl.cast(sq, dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)
    sq_sum = ax.dsl.cast(sq_sum_f, dtype=ax.bf16)
    eps_bf = ax.dsl.cast(ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps), dtype=ax.bf16)
    total = ax.dsl.add(sq_sum, eps_bf, output_dtype=ax.bf16)
    root = ax.dsl.sqrt(ax.dsl.cast(total, dtype=ax.fp32), output_dtype=ax.fp32)
    one = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0)
    inv = ax.dsl.cast(ax.dsl.div(one, root, output_dtype=ax.fp32), dtype=ax.bf16)
    return ax.dsl.mul(x, inv, output_dtype=ax.bf16)


def gdn_recurrent_step_host(q_unscaled, k, v, g, beta, state, q_scale, output_dtype):
    """Exact FP32 recurrence of transformers' torch_recurrent_gated_delta_rule (fallback path):
    q/k/v/beta are cast BF16->FP32, query scaling, decay, kv_mem, delta, state update and readout
    all stay FP32; only the returned output is rounded to output_dtype (BF16)."""
    DK, DV = state.shape[0], state.shape[1]
    q_f = ax.dsl.mul(ax.dsl.cast(q_unscaled, dtype=ax.fp32), q_scale, output_dtype=ax.fp32)
    k_f = ax.dsl.cast(k, dtype=ax.fp32)
    v_f = ax.dsl.cast(v, dtype=ax.fp32)
    beta_f = ax.dsl.cast(beta, dtype=ax.fp32)
    state = ax.dsl.mul(ax.dsl.exp(g, output_dtype=ax.fp32), state, output_dtype=ax.fp32)
    kv_mem = ax.dsl.sum(ax.dsl.mul(k_f.reshape(DK, 1), state, output_dtype=ax.fp32),
                        dim=0, keepdim=True, output_dtype=ax.fp32)
    delta = ax.dsl.mul(ax.dsl.sub(v_f.reshape(1, DV), kv_mem, output_dtype=ax.fp32),
                       beta_f, output_dtype=ax.fp32)
    state = ax.dsl.add(state, ax.dsl.mul(k_f.reshape(DK, 1), delta, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
    out = ax.dsl.sum(ax.dsl.mul(q_f.reshape(DK, 1), state, output_dtype=ax.fp32),
                     dim=0, keepdim=True, output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=output_dtype), state

# the layer weights read from the BF16 prefill banks: kind -> member -> bank name (without b<phase>_)
BANK_OF = {
    "gdn": {"w_gq": "attn_w_q", "w_gk": "attn_w_k", "w_gv": "attn_w_v", "w_z": "attn_w_z", "w_a": "attn_w_a",
            "w_b": "attn_w_b", "w_gate": "mlp_w1", "w_up": "mlp_w2", "w_down": "mlp_w3", "w_out": "attn_w_o"},
    "attn": {"w_q": "attn_w_q", "w_k": "attn_w_k", "w_v": "attn_w_v", "w_gate": "mlp_w1", "w_up": "mlp_w2",
             "w_down": "mlp_w3", "w_o": "attn_w_o"},
}
BANK_NAMES = []  # the k_<bank> inputs, in kernel-input order
ALIGN = 64
PACKS = {"pf": torch.float32, "pb": torch.bfloat16}
SPEC = {}  # "L<j>.<name>" -> (pack, byte offset, shape)
PDT = {}  # pack name -> dtype, in kernel-input order
PES = {}  # pack name -> element bytes


def bank_split(a, kind):
    """a layer's args with w_qkv split into the GDN's q / k / v parts (the banks' tensors)"""
    if kind != "gdn" or "w_qkv" not in a:
        return a
    a = dict(a)
    KD = L.KD
    for n in ("w_qkv",):
        t = a.pop(n)
        a["w_gq"], a["w_gk"], a["w_gv"] = t[:KD], t[KD : 2 * KD], t[2 * KD :]
    return a


def reduce_parts(c, x, partial, tag):
    """x + the cores' fp32 partials, through a shared OCM slot of its own"""
    part = L.shm_tensor((CORES, 1, H), ax.fp32, name="part_" + tag)
    ax.dsl.move(r=part[c : c + 1], x=partial.reshape(1, 1, H))
    axd.pub(part)
    axd.sub(part)
    acc = part[0:1]
    for k in range(1, CORES):
        acc = ax.dsl.add(acc, part[k : k + 1], output_dtype=ax.fp32)
    return ax.dsl.add(x, ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16)


def mlp(c, x1, m, t):
    fs = slice(c * L.FC, (c + 1) * L.FC)
    h2 = rmsnorm(x1, ax.dsl.load(m["ln2"]).reshape(1, 1, H), eps=EPS)
    act = silu_mul(q.proj(h2, q.slice_w(m["w_gate"], rows=fs), t + "mlp_gate"),
                   q.proj(h2, q.slice_w(m["w_up"], rows=fs), t + "mlp_up"), activation_output_dtype=ax.bf16,
                   output_dtype=ax.bf16)
    d = q.proj(act, q.slice_w(m["w_down"], cols=fs), t + "mlp_down", output_dtype=ax.fp32)
    return reduce_parts(c, x1, d, t + "m")


def gdn_layer(c, xt, m, state, cq, ck, cv_, t):
    """one GDN layer; value heads in HF order (core c: key heads c * KHC .., value heads c * KHC * REP .., contiguous),
    conv state as q / k / v tensors [1, CONV - 1, width] (oldest row first)"""
    NK, DK, DV, KD, CONV, KHC, REP = L.NK, L.DK, L.DV, L.KD, L.CONV, L.KHC, L.REP
    VC = KHC * REP  # value heads per core
    h = rmsnorm(xt, ax.dsl.load(m["ln1"]).reshape(1, 1, H), eps=EPS)

    def cv(row0, col0, n, st, i):
        part, r0 = ("w_gq", 0) if row0 < KD else ("w_gk", KD) if row0 < 2 * KD else ("w_gv", 2 * KD)
        w = q.slice_w(m[part], rows=slice(row0 - r0, row0 - r0 + n))
        pr = q.proj(h, w, f"{t}gdn_qkv{i}")
        return conv_silu_host(pr, m["conv_w"][row0 : row0 + n], st[:, :, col0 : col0 + n],
                              st[:, :, col0 : col0 + n], CONV, f"{t}gdn_conv{i}")

    qm = cv(c * KHC * DK, c * KHC * DK, KHC * DK, cq, 0).reshape(1, 1, KHC, DK)
    km = cv(KD + c * KHC * DK, c * KHC * DK, KHC * DK, ck, 1).reshape(1, 1, KHC, DK)
    vm = cv(2 * KD + c * VC * DV, c * VC * DV, VC * DV, cv_, 2).reshape(1, 1, VC, DV)
    vs = slice(c * VC, (c + 1) * VC)
    z = q.proj(h, q.slice_w(m["w_z"], rows=slice(c * VC * DV, (c + 1) * VC * DV)), t + "gdn_z").reshape(1, 1, VC, DV)
    b = q.proj(h, m["w_b"], t + "gdn_b")[:, :, vs]
    a = q.proj(h, m["w_a"], t + "gdn_a")[:, :, vs]
    q_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=DK**-0.5)
    # host applies l2norm in BF16, casts to FP32, then scales by 1/sqrt(DK) in FP32
    qt = [l2norm_host(qm[:, :, j : j + 1, :].reshape(1, DK)) for j in range(KHC)]
    kt = [l2norm_host(km[:, :, j : j + 1, :].reshape(1, DK)) for j in range(KHC)]
    a_log_t, dt_bias_t = ax.dsl.load(m["a_log"][vs]), ax.dsl.load(m["dt_bias"][vs])
    core = ax.dsl.create_tensor((1, 1, VC, DV), ax.bf16, name=t + "gdn_core")
    for hl in range(VC):
        j = hl // REP  # the key head of HF value head c * VC + hl
        g, beta = gdn_gate(a[:, :, hl : hl + 1].reshape(1, 1), b[:, :, hl : hl + 1].reshape(1, 1), a_log_t[hl : hl + 1],
                           dt_bias_t[hl : hl + 1])
        vh = c * VC + hl
        st = ax.dsl.load(state[vh : vh + 1]).reshape(DK, DV)
        o_h, st = gdn_recurrent_step_host(qt[j], kt[j], vm[:, :, hl : hl + 1, :].reshape(1, DV), g, beta, st, q_scale, ax.bf16)
        ax.dsl.move(x=o_h.reshape(1, 1, 1, DV), r=core[:, :, hl : hl + 1, :])
        ax.dsl.store(x=st.reshape(1, DK, DV), r=state[vh : vh + 1])
    normed = rmsnorm_gated(core, ax.dsl.load(m["norm_w"]).reshape(1, 1, 1, DV), eps=EPS)
    gated = ax.dsl.mul(ax.dsl.cast(normed, dtype=ax.fp32), ax.dsl.silu(z, output_dtype=ax.fp32),
                       output_dtype=ax.bf16).reshape(1, 1, VC * DV)
    wo = q.slice_w(m["w_out"], cols=slice(c * VC * DV, (c + 1) * VC * DV))
    o = q.proj(gated, wo, t + "gdn_out", output_dtype=ax.fp32)
    return mlp(c, reduce_parts(c, xt, o, t + "a"), m, t)


def kv_write_paged(kv, k, v, krow):
    """the new K / V row (all heads) into the paged cache: K at flat row krow (page p, row r: p * 2 * BC + r), V at
    krow + BC; then a zero read back from them (whatever depends on it runs after this core's store landed)"""
    HKV, D, BC, NBLK = L.HKV, L.D, L.BC, L.NBLK
    flat = kv.reshape(NBLK * 2 * BC, HKV * D)
    vrow = ax.dsl.add(krow, ax.dsl.from_numpy(np.array([BC], dtype=np.int32)), output_dtype=ax.int32)
    ax.dsl.select_scatter(k.reshape(1, HKV * D), krow, dim=0, r=flat)
    ax.dsl.select_scatter(v.reshape(1, HKV * D), vrow, dim=0, r=flat)
    kb = ax.dsl.index_select(flat, krow, dim=0)
    vb = ax.dsl.index_select(flat, vrow, dim=0)
    back = ax.dsl.add(ax.dsl.cast(kb[:, 0:1], dtype=ax.fp32), ax.dsl.cast(vb[:, 0:1], dtype=ax.fp32),
                      output_dtype=ax.fp32)
    return ax.dsl.mul(back.reshape(1), ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=0.0), output_dtype=ax.fp32)


def attn_layer(c, xt, m, cs, pn, mask, kv, t):
    assert L.DEC_SPLIT
    QH, QW, D, G_, HKV, ROT, LMAX = L.QH, L.QW, L.D, L.G, L.HKV, L.ROT, L.LMAX
    cos_t, sin_t = ax.dsl.load(cs[0:1]), ax.dsl.load(cs[1:2])
    h = rmsnorm(xt, ax.dsl.load(m["ln1"]).reshape(1, 1, H), eps=EPS)
    qg = q.proj(h, q.slice_w(m["w_q"], rows=slice(c * QH * QW, (c + 1) * QH * QW)), t + "attn_q").reshape(1, QH, QW)
    qh = rmsnorm(qg[:, :, 0:D], ax.dsl.load(m["q_norm"]).reshape(1, 1, D), eps=EPS)
    qh = rope(qh, cos_t, sin_t, rotary_dim=ROT)
    hk0, hk1 = (c * QH) // G_, ((c + 1) * QH - 1) // G_
    scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / math.sqrt(D))
    attn = ax.dsl.create_tensor((1, QH, D), ax.bf16, ax.MemoryType.OCM, name=t + "attn")
    p = ax.dsl.cast(ax.dsl.load(pn[0:1]), dtype=ax.uint32)
    # each core projects HKV / CORES KV heads; the K / V rows (and, splitting the blocks, the scaled queries) go
    # through shared OCM in one exchange, then every core writes the whole K / V row itself and reads only after its
    # own write: the KV weights read once per call, not once per core
    HC, QD = HKV // CORES, QH * D
    ks = slice(c * HC * D, (c + 1) * HC * D)
    kc_ = rmsnorm(q.proj(h, q.slice_w(m["w_k"], rows=ks), t + "attn_k").reshape(1, HC, D),
                  ax.dsl.load(m["k_norm"]).reshape(1, 1, D), eps=EPS)
    kc_ = rope(kc_, cos_t, sin_t, rotary_dim=ROT)
    vc_ = q.proj(h, q.slice_w(m["w_v"], rows=ks), t + "attn_v").reshape(1, HC, D)
    qs = ax.dsl.mul(qh.reshape(QH, D), scale, output_dtype=ax.bf16)
    W_ = (QD if L.DEC_SPLIT else 0) + 2 * HC * D
    ex = L.shm_tensor((CORES, W_), ax.bf16, name=t + "qkv_all")
    o0 = QD if L.DEC_SPLIT else 0
    if L.DEC_SPLIT:
        ax.dsl.move(r=ex[c : c + 1, 0:QD], x=qs.reshape(1, QD))
    ax.dsl.move(r=ex[c : c + 1, o0 : o0 + HC * D], x=kc_.reshape(1, HC * D))
    ax.dsl.move(r=ex[c : c + 1, o0 + HC * D : o0 + 2 * HC * D], x=vc_.reshape(1, HC * D))
    axd.pub(ex)
    axd.sub(ex)
    k = ax.dsl.create_tensor((CORES, HC * D), ax.bf16, ax.MemoryType.OCM, name=t + "k_row")
    v = ax.dsl.create_tensor((CORES, HC * D), ax.bf16, ax.MemoryType.OCM, name=t + "v_row")
    ax.dsl.move(r=k, x=ex[:, o0 : o0 + HC * D])
    ax.dsl.move(r=v, x=ex[:, o0 + HC * D : o0 + 2 * HC * D])
    zero = kv_write_paged(kv, k.reshape(1, HKV, D), v.reshape(1, HKV, D), ax.dsl.load(pn[2:3])).reshape(1, 1)
    qa = ax.dsl.create_tensor((CORES, QD), ax.bf16, ax.MemoryType.OCM, name=t + "q_heads")
    ax.dsl.move(r=qa, x=ex[:, 0:QD])
    qa = qa.reshape(L.HQ, D)
    qa = ax.dsl.add(qa, ax.dsl.cast(zero, dtype=ax.bf16), output_dtype=ax.bf16)  # exact: + 0
    attention_split_qa(c, qa, kv, pn[1:2], mask, attn, t)
    gated = (sigmoid_mul(attn, qg[:, :, D : 2 * D], activation_output_dtype=ax.bf16, output_dtype=ax.bf16) if q.GATE
             else attn).reshape(1, 1, QH * D)
    wo = q.slice_w(m["w_o"], cols=slice(c * QH * D, (c + 1) * QH * D))
    o = q.proj(gated, wo, t + "attn_o", output_dtype=ax.fp32)
    return mlp(c, reduce_parts(c, xt, o, t + "a"), m, t)


def attention_split_qa(c, qa, kv, nblk, mask, attn, tag=""):
    """q35_layer_mc.attention_split on the queries of all heads qa [HQ, D] (scaled, + 0 after the own KV write) the
    caller exchanged already: the cache blocks over the cores, partials merged per core's own heads into attn"""
    import ml_dtypes
    HQ, QH, D, HKV, BC, NBLK, G_ = L.HQ, L.QH, L.D, L.HKV, L.BC, L.NBLK, L.G
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_start = ax.dsl.from_numpy(np.array([c], dtype=np.int32), prefix=f"{tag}split_start")
    range_step = ax.dsl.from_numpy(np.array([CORES], dtype=np.int32), prefix=f"{tag}split_step")
    range_stop = ax.dsl.load(nblk)
    oi = ax.dsl.zeros(shape=(HQ, D), dtype=ax.bf16)
    li = ax.dsl.zeros(shape=(HQ,), dtype=ax.fp32)
    mi = ax.dsl.full(shape=(HQ, 1), dtype=ax.bf16, fill_value=-3e38)
    zero_col = ax.dsl.zeros(shape=(HQ, 1), dtype=ax.bf16)
    index = ax.dsl.zeros(shape=(1,), dtype=ax.int32)

    def body(index, kv, mask, qa, mi, li, oi, zero_col, minus_1):
        loop_mi, loop_li, loop_oi = mi, li, oi
        page = ax.dsl.index_select(kv.reshape(NBLK, 2 * BC * HKV * D), index, dim=0).reshape(2 * BC, HKV * D)
        kb, vb = page[0:BC], page[BC : 2 * BC]
        mj = L.mask_block(mask, index, 1)
        m_s = ax.dsl.create_tensor(shape=(HQ, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = ax.dsl.matmul(qa[hk * G_ : (hk + 1) * G_, :], kb[:, hk * D : (hk + 1) * D], transposed=True,
                               output_dtype=ax.bf16)
            ax.dsl.add(sj, mj, output_dtype=ax.bf16, r=m_s[hk * G_ : (hk + 1) * G_, 1 : 1 + BC])
        m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj[hk * G_ : (hk + 1) * G_, :], vb[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij[hk * G_ : (hk + 1) * G_, :])
        ratio_oi = ax.dsl.mul(ratio.reshape(HQ, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return (kv, mask, qa, loop_mi, loop_li, loop_oi, zero_col, minus_1)

    (kv, mask, qa, mi, li, oi, zero_col, minus_1) = ax.dsl.range(
        index, range_start, range_stop, range_step, body, kv, mask, qa, mi, li, oi, zero_col, minus_1)
    part = L.shm_tensor((CORES, HQ, 2 + D), ax.fp32, name=tag + "attn_part")
    ax.dsl.move(r=part[c : c + 1, :, 0:1], x=ax.dsl.cast(mi, dtype=ax.fp32).reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 1:2], x=li.reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 2:], x=ax.dsl.cast(oi, dtype=ax.fp32).reshape(1, HQ, D))
    axd.pub(part)
    axd.sub(part)
    hs = slice(c * QH, (c + 1) * QH)
    m_all = part[0:1, hs, 0:1].reshape(QH, 1)
    for k_ in range(1, CORES):
        m_all = ax.dsl.maximum(m_all, part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1))
    l_sum, o_sum = None, None
    for k_ in range(CORES):
        w = ax.dsl.exp(ax.dsl.sub(part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1), m_all, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
        lw = ax.dsl.mul(part[k_ : k_ + 1, hs, 1:2].reshape(QH, 1), w, output_dtype=ax.fp32)
        ow = ax.dsl.mul(part[k_ : k_ + 1, hs, 2:].reshape(QH, D), w, output_dtype=ax.fp32)
        l_sum = lw if l_sum is None else ax.dsl.add(l_sum, lw, output_dtype=ax.fp32)
        o_sum = ow if o_sum is None else ax.dsl.add(o_sum, ow, output_dtype=ax.fp32)
    ax.dsl.div(o_sum, l_sum, output_dtype=ax.bf16, r=attn.reshape(QH, D))


def members(src, j, banks):
    """layer j's parameters: the bank slices and the pack members"""
    m = {}
    kind = KINDS[j]
    for n, bn in BANK_OF[kind].items():
        t = banks["k_b%d_%s" % (j % 4, bn)]
        m[n] = t[j // 4 : j // 4 + 1].reshape(*t.shape[1:])
    for key, (p, off, shape) in SPEC.items():
        lj, n = key.split(".", 1)
        if lj != f"L{j}":
            continue
        es = PES[p]
        numel = int(np.prod(shape))
        m[n] = src[p][off // es : off // es + numel].reshape(*shape)
    return m


def group_body(x, packs, cs, pn, mask, out, io, banks):
    c = ax.program_id(0)
    L.SHM_LIVE.clear()
    xt = ax.dsl.load(x)
    for j, kind in enumerate(KINDS):
        m = members(packs, j, banks)
        if kind == "gdn":
            xt = gdn_layer(c, xt, m, *io[j], f"L{j}_")
        else:
            xt = attn_layer(c, xt, m, cs, pn, mask, io[j][0], f"L{j}_")
    if c == 0:
        ax.dsl.store(L.keep_shm(xt), r=out)


def kernel_source():
    outs, ios = [], []
    for j, kind in enumerate(KINDS):
        names = [f"st{j}", f"cq{j}", f"ck{j}", f"cv{j}"] if kind == "gdn" else [f"kv{j}"]
        outs += names
        ios.append("(" + ", ".join(names) + ",)")
    packs = list(PDT)
    params = ", ".join(["x"] + packs + BANK_NAMES + ["cs", "pn", "mask", "out"] + outs)
    pd = ", ".join(f"{p}={p}" for p in packs)
    bd = ", ".join(f"{p}={p}" for p in BANK_NAMES)
    io = ", ".join(ios)
    return (f"import q35_group_bf16 as Q\n\n\ndef group_kernel({params}):\n"
            f"    Q.group_body(x, dict({pd}), cs, pn, mask, out, [{io}], dict({bd}))\n"
            f"    return {', '.join(['out'] + outs)}\n"), outs


def main():
    sys.modules["q35_group_bf16"] = sys.modules[__name__]
    out_dir = os.path.abspath(sys.argv[1])
    os.makedirs(out_dir, exist_ok=True)
    W = q.Weights(q.MODEL)
    args, raw = [], []
    for j, kind in enumerate(KINDS):
        mk = (lambda j=j, kind=kind: q.gdn_args(W, FIRST + j) if kind == "gdn" else q.attn_args(W, FIRST + j))  # noqa: E731
        q.VORDER = "tiled"
        raw.append(mk())
        q.VORDER = "grouped"
        args.append(bank_split(mk(), kind))
    q.VORDER = "tiled"

    # the members in the layer kernel's input order, the banked weights removed
    def order(kind):
        names = q.GDN_ORDER if kind == "gdn" else q.ATTN_ORDER
        out = []
        for n in names:
            out += ["w_gq", "w_gk", "w_gv"] if n == "w_qkv" else [n]
        return out

    items = [(f"L{j}.{n}", j, args[j][n]) for j, kind in enumerate(KINDS) for n in order(kind)
             if torch.is_tensor(args[j].get(n)) and n not in BANK_OF[kind]]
    bank_t = {}
    for ph in range(4):
        kind = KINDS[ph]
        for n, bn in BANK_OF[kind].items():
            bank_t["k_b%d_%s" % (ph, bn)] = torch.stack([args[j][n] for j in range(ph, G, 4)])
    BANK_NAMES[:] = list(bank_t)

    used = {p: 0 for p in PACKS}
    SPEC.clear()
    for key, j, tns in items:
        if not torch.is_tensor(tns):
            continue
        p = "pb" if tns.dtype == torch.bfloat16 else "pf"
        assert tns.dtype in (torch.float32, torch.bfloat16), (key, tns.dtype)
        es = tns.element_size()
        off = (used[p] + ALIGN - 1) // ALIGN * ALIGN
        SPEC[key] = (p, off, tuple(tns.shape))
        used[p] = off + tns.numel() * es
    PDT.update({p: PACKS[p] for p in PACKS})
    PES.update({p: torch.tensor([], dtype=dt).element_size() for p, dt in PDT.items()})
    es = {p: torch.tensor([], dtype=dt).element_size() for p, dt in PDT.items()}
    sizes = {p: max(es[p], (used[p] + ALIGN - 1) // ALIGN * ALIGN) for p in PDT}
    logger.info("packs: " + ", ".join(f"{p} {sizes[p]}" for p in PDT))

    pk = {p: torch.zeros(sizes[p] // es[p], dtype=dt) for p, dt in PDT.items()}
    for key, (p, off, shape) in SPEC.items():
        j = int(key.split(".", 1)[0][1:])
        n = key.split(".", 1)[1]
        tns = args[j][n].reshape(-1)
        pk[p][off // es[p] : off // es[p] + tns.numel()] = tns

    src, outs = kernel_source()
    build = os.path.abspath(os.environ.get("DUMP", "out_q35_group_bf16"))
    os.makedirs(f"{build}/grp", exist_ok=True)
    tag = "".join("g" if k == "gdn" else "a" for k in KINDS)
    modname = f"group_bf16_k_{tag}_{FIRST}"
    with open(f"{build}/grp/{modname}.py", "w") as f:
        f.write(src)
    sys.path.insert(0, f"{build}/grp")
    fn = __import__(modname).group_kernel
    single = {"gdn": L.kern(q.gdn_layer, "g1"), "attn": L.kern(q.attn_layer, "a1")}
    os.chdir(f"{build}/grp")
    kg = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=f"{build}/grp")(fn)
    LMAX, BC, NV, DK, DV, CONV, KD, VD, HKV, D = L.LMAX, L.BC, L.NV, L.DK, L.DV, L.CONV, L.KD, L.VD, L.HKV, L.D
    state = {"1": [torch.zeros((NV, DK, DV)) if k == "gdn" else torch.zeros((LMAX, HKV * D), dtype=torch.half)
                   for k in KINDS]}
    conv = {"1": [torch.zeros((1, CONV - 1, 2 * KD + VD), dtype=torch.bfloat16) if k == "gdn" else
                  torch.zeros((LMAX, HKV * D), dtype=torch.half) for k in KINDS]}
    gio = [[torch.zeros((NV, DK, DV)), torch.zeros((1, CONV - 1, KD), dtype=torch.bfloat16),
            torch.zeros((1, CONV - 1, KD), dtype=torch.bfloat16), torch.zeros((1, CONV - 1, VD), dtype=torch.bfloat16)]
           if k == "gdn" else [torch.zeros((LMAX // BC, 2, BC, HKV * D), dtype=torch.bfloat16)] for k in KINDS]
    REP_, NK_ = NV // L.NK, L.NK
    to_tiled = torch.tensor([(t % NK_) * REP_ + t // NK_ for t in range(NV)])
    kpfx = os.environ.get("KPFX", "qwen35")
    name = f"{kpfx}_group{G}_{tag}_bf16_kvc_c{LMAX}"
    dst = board_io.kernel_file(out_dir, name, CORES)
    with open(dst[: -len(".axmodel")] + ".layout", "w") as f:
        for p in PDT:
            f.write(f"{p} - 0 {sizes[p]}\n")
        for key, (p, off, shape) in SPEC.items():
            numel = int(np.prod(shape))
            f.write(f"{key} {p} {off} {numel * es[p]}\n")

    if os.environ.get("COMPILE_ONLY") == "1":
        cs, sn = L.rope_rows(0)
        x0 = torch.zeros((1, 1, H), dtype=torch.bfloat16)
        o = torch.zeros((1, 1, H), dtype=torch.bfloat16)
        case = dict(pk, **bank_t, x=x0, out=o, cs=torch.cat([cs, sn]),
                    pn=torch.tensor([0, 1, 0], dtype=torch.int32), mask=L.mask_rows(0))
        names_iter = iter(outs)
        for j in range(len(KINDS)):
            for t_ in gio[j]:
                case[next(names_iter)] = t_
        os.chdir(f"{build}/grp")
        ax.init(chip_num=1, core_num=CORES)
        path = kg[CORES].compile(*[case[n] for n in L.order(fn)])
        shutil.copy(path, dst)
        logger.info(f"wrote {dst} ({os.path.getsize(dst)} bytes) compile-only, layout written")
        return
    worst = 1.0
    for step in range(L.STEPS):
        x0 = L.tokens(W, step)
        x0_ref = x0
        cs, sn = L.rope_rows(step)
        att = dict(cos=cs, sin=sn, pos=torch.tensor([step], dtype=torch.int32),
                   nblk=torch.tensor([step // BC + 1], dtype=torch.int32), mask=L.mask_rows(step))
        x = x0_ref
        for j, kind in enumerate(KINDS):
            o = torch.zeros((1, 1, H), dtype=torch.bfloat16)
            case = dict(raw[j], x=x, out=o)
            if kind == "gdn":
                so, co = torch.zeros_like(state["1"][j]), torch.zeros_like(conv["1"][j])
                case.update(state_in=state["1"][j], conv_in=conv["1"][j], state_out=so, conv_out=co)
            else:
                case.update(att, kc=state["1"][j], vc=conv["1"][j])
                q.RESIDENT.update(kc=state["1"][j].clone(), vc=conv["1"][j].clone())
            os.chdir(f"{L.BUILD}/{'g1' if kind == 'gdn' else 'a1'}")
            L.run(single[kind], 1, case, L.order(q.gdn_layer if kind == "gdn" else q.attn_layer))
            q.RESIDENT.clear()
            if kind == "gdn":
                state["1"][j], conv["1"][j] = so, co
            x = o
        ref = x
        o = torch.zeros((1, 1, H), dtype=torch.bfloat16)
        krow = (step // BC) * 2 * BC + step % BC
        case = dict(pk, **bank_t, x=x0, out=o, cs=torch.cat([cs, sn]),
                    pn=torch.tensor([step, step // BC + 1, krow], dtype=torch.int32), mask=att["mask"])
        # the state outputs in kernel order, the same tensors as the reference's
        names_iter = iter(outs)
        for j in range(len(KINDS)):
            for t_ in gio[j]:
                n = next(names_iter)
                case[n] = t_
                q.RESIDENT[n] = t_.clone()
        os.chdir(f"{build}/grp")
        ax.init(chip_num=1, core_num=CORES)
        kg[CORES](*[case[n] for n in L.order(fn)])
        q.RESIDENT.clear()
        cval = L.cos(o, ref)
        same = bool(torch.equal(o.view(torch.int16), ref.view(torch.int16)))
        sc = min([L.cos(gio[j][0][to_tiled], state["1"][j]) for j, k in enumerate(KINDS) if k == "gdn"] or [1.0])
        kvc = min([L.cos(gio[j][0][: step // BC + 1, 0].reshape(-1, HKV * D)[: step + 1].float(),
                         state["1"][j][: step + 1].float()) for j, k in enumerate(KINDS) if k == "attn"] or [1.0])
        logger.info(f"group step {step}: worst K cache cos {kvc:.6f}")
        logger.info(f"group {tag} step {step}: out cos {cval:.6f} (bitwise {same}), worst gdn state cos {sc:.6f}")
        worst = min(worst, cval)
    cands = glob.glob(f"{build}/grp/cache/group_kernel.*.compiled.axmodel")
    if not cands:  # the cad toolchain's cache (the 791 one wrote beside the kernel)
        cands = glob.glob(os.path.expanduser("~/.cache/axdsl/group_kernel.*.compiled.axmodel"))
    path = max(cands, key=os.path.getmtime)
    shutil.copy(path, dst)
    logger.info(f"wrote {dst} ({os.path.getsize(dst)} bytes) and its layout (worst cos {worst:.6f})")
    logger.info(f"ACCEPT group out cos {worst:.6f} ({'PASS' if worst >= 0.9995 else 'FAIL'})")
    assert worst >= 0.9995, worst


if __name__ == "__main__":
    main()
