#!/usr/bin/env python3
"""Staged BF16 ax-dsl kernels for the Haru VibeVoice decoder.

One kernel per stage (stem+8 blocks @2048; up+3 blocks @1024/512/256/128/64/32;
stage6 also contains the final head conv).  IO (custom runner):
  stage0: latent f32 [1,64], states bf16 [flat], stem_w/stem_b, ..., out_x bf16 [1,2048], next_states bf16 [flat]
  stage1..5: x bf16 [T_in,Cin], states bf16 [flat], up_w/up_b, ..., out_x bf16 [T_out,Cout], next_states bf16 [flat]
  stage6: like stage1..5 + head_w/head_b, outputs pcm f32 [3200], out_x bf16 [3200,32], next_states bf16 [flat]

Weights are packed by gen_decoder_pack.py, stacked across the stage's blocks.
State flat layout (BF16 time-major):
  stage0: stem [6,64] then 8 block states [6,2048]
  stage s>=1: up [stride,Cout] then 3 block states [6,Cout] (stage6 also head [6,32])
"""
from __future__ import annotations
import argparse, os, shutil
from pathlib import Path
import torch
import axnn.dsl as ax
from axnn.dsl.kernels.utils.linear import linear

DIMS = [2048, 1024, 512, 256, 128, 64, 32]
RATIOS = [8, 5, 5, 4, 2, 2]
DEPTHS = [8, 3, 3, 3, 3, 3, 3]
TS = [1, 8, 40, 200, 800, 1600, 3200]
EPS = 1e-5


def _bf(x): return ax.dsl.cast(x, dtype=ax.bf16)
def _f32(x): return ax.dsl.cast(x, dtype=ax.fp32)
def otile(cols: int) -> int: return max(16, min(256, (512 * 1024) // (cols * 2)))


def _lin(x, w, name, cols: int):
    return linear(x, w, None, name, output_dtype=ax.fp32, oc_tile_size=otile(cols))


def rmsnorm_dec(x, weight_bf16, C: int, eps: float = EPS):
    """F.rms_norm(x.float(), (C,), eps).to(bf16) * weight (bf16)."""
    xf = _f32(x)
    sq = ax.dsl.mul(xf, xf, output_dtype=ax.fp32)
    ss = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv_c = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / C)
    mean = ax.dsl.mul(ss, inv_c, output_dtype=ax.fp32)
    eps_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)
    den = ax.dsl.sqrt(ax.dsl.add(mean, eps_f, output_dtype=ax.fp32), output_dtype=ax.fp32)
    normed = _bf(ax.dsl.div(xf, den, output_dtype=ax.fp32))
    return ax.dsl.mul(normed, weight_bf16, output_dtype=ax.bf16)


def conv_depthwise_silu_none(x, st, w_ocm, b_ocm, T: int, C: int):
    """Causal depthwise conv1d (kernel 7, no activation) matching CausalConv1d.forward.
    x [T,C] bf16, st [6,C] bf16, w_ocm [7,C] bf16, b_ocm [1,C] bf16."""
    xcat = ax.dsl.concat(st, x, dim=0)           # [T+6, C]
    nst = xcat[T:T + 6, :]                        # last 6 rows
    acc = None
    for k in range(7):
        src = xcat[k:k + T, :]                    # [T, C]
        tap = w_ocm[k:k + 1, :].reshape(1, C)     # [1, C] bf16
        prod = ax.dsl.mul(src, tap, output_dtype=ax.fp32)
        acc = prod if acc is None else ax.dsl.add(acc, prod, output_dtype=ax.fp32)
    bias = _f32(b_ocm.reshape(1, C))
    y = _bf(ax.dsl.add(acc, bias, output_dtype=ax.fp32))
    return y, nst


def block_bf16(x, st, m, b: int, T: int, C: int, tag: str):
    # norm -> causal depthwise conv -> residual (*gamma)
    nw = ax.dsl.load(m["norm_w"][b:b + 1]).reshape(1, C)
    xn = rmsnorm_dec(x, nw, C)
    cw = ax.dsl.load(m["conv_w"][b:b + 1]).reshape(7, C)
    cb = ax.dsl.load(m["conv_b"][b:b + 1]).reshape(1, C)
    y, nst = conv_depthwise_silu_none(xn, st, cw, cb, T, C)
    gamma = ax.dsl.load(m["gamma"][b:b + 1]).reshape(1, C)
    x = ax.dsl.add(x, ax.dsl.mul(y, gamma, output_dtype=ax.bf16), output_dtype=ax.bf16)

    # ffn: rmsnorm -> fc1 (+bias) -> gelu -> fc2 (+bias) -> residual (*ffn_gamma)
    fnw = ax.dsl.load(m["ffn_norm_w"][b:b + 1]).reshape(1, C)
    h = rmsnorm_dec(x, fnw, C)
    w1 = m["fc1_w"][b * 4 * C:(b + 1) * 4 * C, :]
    h1 = _lin(h, w1, f"{tag}_{b}_fc1", C)
    b1 = ax.dsl.load(m["fc1_b"][b:b + 1]).reshape(1, 4 * C)
    h1 = _bf(ax.dsl.add(h1, _f32(b1), output_dtype=ax.fp32))
    act = ax.dsl.gelu(_f32(h1), output_dtype=ax.bf16)
    w2 = m["fc2_w"][b * C:(b + 1) * C, :]
    h2 = _lin(act, w2, f"{tag}_{b}_fc2", 4 * C)
    b2 = ax.dsl.load(m["fc2_b"][b:b + 1]).reshape(1, C)
    h2 = _bf(ax.dsl.add(h2, _f32(b2), output_dtype=ax.fp32))
    fgamma = ax.dsl.load(m["ffn_gamma"][b:b + 1]).reshape(1, C)
    x = ax.dsl.add(x, ax.dsl.mul(h2, fgamma, output_dtype=ax.bf16), output_dtype=ax.bf16)
    return x, nst


def conv_transpose_bf16(x, st_up, up_w, up_b, T_in: int, Cin: int, stride: int, Cout: int, tag: str):
    """CausalConvTranspose1d: weight packed as [2*stride*Cout, Cin] rows [tap*Cout+co]."""
    phases = []
    next_rows = []
    ub = ax.dsl.load(up_b).reshape(1, Cout)  # bf16
    for j in range(stride):
        wc = up_w[j * Cout:(j + 1) * Cout, :]
        wp = up_w[(stride + j) * Cout:(stride + j + 1) * Cout, :]
        cur = _lin(x, wc, f"{tag}_upc{j}", Cin)   # [T_in,Cout] fp32
        prv = _lin(x, wp, f"{tag}_upp{j}", Cin)   # [T_in,Cout] fp32
        st_j = st_up[j:j + 1, :]                  # [1,Cout] bf16
        # conv_transpose output (no state/bias yet): t=0 uses only cur; t>=1 adds prev row
        if T_in == 1:
            y_bf = _bf(cur)
        else:
            zrow = ax.dsl.zeros(shape=(1, Cout), dtype=ax.fp32)
            prev_shift = ax.dsl.concat(zrow, prv[0:T_in - 1, :], dim=0)
            y_bf = _bf(ax.dsl.add(cur, prev_shift, output_dtype=ax.fp32))
        # host adds state to the first stride outputs AFTER conv rounding, then adds bias
        row0 = ax.dsl.add(y_bf[0:1, :], st_j, output_dtype=ax.bf16)
        if T_in == 1:
            y_plus = row0
        else:
            y_plus = ax.dsl.concat(row0, y_bf[1:T_in, :], dim=0)
        out_j = ax.dsl.add(y_plus, ub, output_dtype=ax.bf16)  # [T_in,Cout] bf16
        phases.append(out_j.reshape(T_in, 1, Cout))
        next_rows.append(_bf(prv[T_in - 1:T_in, :]))          # [1,Cout]
    x_out = ax.dsl.concat(*phases, dim=1).reshape(T_in * stride, Cout)
    nst_up = ax.dsl.concat(*next_rows, dim=0)                  # [stride,Cout]
    return x_out, nst_up


def _load_states(states, total: int):
    return ax.dsl.load(states)  # [total] bf16 local OCM tensor


def stage0_kernel(latent, states, stem_w, stem_b, fc1_w, fc2_w, norm_w, conv_w, conv_b,
                  gamma, ffn_norm_w, ffn_gamma, fc1_b, fc2_b, out_x, next_states):
    T, C, depth = 1, 2048, 8
    x_lat = _bf(ax.dsl.load(latent).reshape(1, 64))
    st_all = _load_states(states, 384 + depth * 6 * C)
    st_stem = st_all[0:384].reshape(6, 64)
    xcat = ax.dsl.concat(st_stem, x_lat, dim=0)             # [7,64]
    ax.dsl.store(xcat[1:7, :].reshape(384), r=next_states[0:384])
    stem_out = _lin(xcat.reshape(1, 448), stem_w, "stem", 448)
    sb = ax.dsl.load(stem_b).reshape(1, C)
    x = _bf(ax.dsl.add(stem_out, _f32(sb), output_dtype=ax.fp32))
    m = dict(fc1_w=fc1_w, fc2_w=fc2_w, norm_w=norm_w, conv_w=conv_w, conv_b=conv_b,
             gamma=gamma, ffn_norm_w=ffn_norm_w, ffn_gamma=ffn_gamma, fc1_b=fc1_b, fc2_b=fc2_b)
    for b in range(depth):
        off = 384 + b * 6 * C
        st = st_all[off:off + 6 * C].reshape(6, C)
        x, nst = block_bf16(x, st, m, b, T, C, "b0")
        ax.dsl.store(nst.reshape(6 * C), r=next_states[off:off + 6 * C])
    ax.dsl.store(x.reshape(1, C), r=out_x)
    return out_x, next_states


def make_stage_mid_kernel(stage: int, func_name: str):
    """Build a kernel function for stage 1..5 with a stable signature."""
    def kernel(x, states, up_w, up_b, fc1_w, fc2_w, norm_w, conv_w, conv_b,
               gamma, ffn_norm_w, ffn_gamma, fc1_b, fc2_b, out_x, next_states):
        x = ax.dsl.load(x)
        Cin, Cout = DIMS[stage - 1], DIMS[stage]
        T_in = TS[stage - 1]
        stride = RATIOS[stage - 1]
        T = T_in * stride
        depth = DEPTHS[stage]
        st_all = _load_states(states, stride * Cout + depth * 6 * Cout)
        st_up = st_all[0:stride * Cout].reshape(stride, Cout)
        x2, nst_up = conv_transpose_bf16(x, st_up, up_w, up_b, T_in, Cin, stride, Cout, f"s{stage}")
        ax.dsl.store(nst_up.reshape(stride * Cout), r=next_states[0:stride * Cout])
        m = dict(fc1_w=fc1_w, fc2_w=fc2_w, norm_w=norm_w, conv_w=conv_w, conv_b=conv_b,
                 gamma=gamma, ffn_norm_w=ffn_norm_w, ffn_gamma=ffn_gamma, fc1_b=fc1_b, fc2_b=fc2_b)
        for b in range(depth):
            off = stride * Cout + b * 6 * Cout
            st = st_all[off:off + 6 * Cout].reshape(6, Cout)
            x2, nst = block_bf16(x2, st, m, b, T, Cout, f"s{stage}")
            ax.dsl.store(nst.reshape(6 * Cout), r=next_states[off:off + 6 * Cout])
        ax.dsl.store(x2.reshape(T, Cout), r=out_x)
        return out_x, next_states
    kernel.__name__ = func_name
    return kernel


def stage6_kernel(x, states, up_w, up_b, fc1_w, fc2_w, norm_w, conv_w, conv_b,
                  gamma, ffn_norm_w, ffn_gamma, fc1_b, fc2_b, head_w, head_b,
                  pcm, out_x, next_states):
    x = ax.dsl.load(x)
    stage = 6
    Cin, Cout = DIMS[5], DIMS[6]      # 64 -> 32
    T_in, stride = TS[5], RATIOS[5]   # 1600, 2
    T, depth = T_in * stride, DEPTHS[6]  # 3200, 3
    total_states = stride * Cout + depth * 6 * Cout + 6 * Cout
    st_all = _load_states(states, total_states)
    st_up = st_all[0:stride * Cout].reshape(stride, Cout)
    x2, nst_up = conv_transpose_bf16(x, st_up, up_w, up_b, T_in, Cin, stride, Cout, "s6")
    ax.dsl.store(nst_up.reshape(stride * Cout), r=next_states[0:stride * Cout])
    m = dict(fc1_w=fc1_w, fc2_w=fc2_w, norm_w=norm_w, conv_w=conv_w, conv_b=conv_b,
             gamma=gamma, ffn_norm_w=ffn_norm_w, ffn_gamma=ffn_gamma, fc1_b=fc1_b, fc2_b=fc2_b)
    for b in range(depth):
        off = stride * Cout + b * 6 * Cout
        st = st_all[off:off + 6 * Cout].reshape(6, Cout)
        x2, nst = block_bf16(x2, st, m, b, T, Cout, "s6")
        ax.dsl.store(nst.reshape(6 * Cout), r=next_states[off:off + 6 * Cout])
    # final head conv 32 -> 1, kernel 7
    hoff = stride * Cout + depth * 6 * Cout
    st_head = st_all[hoff:hoff + 6 * Cout].reshape(6, Cout)
    xcat = ax.dsl.concat(st_head, x2, dim=0)     # [T+6, 32]
    ax.dsl.store(xcat[T:T + 6, :].reshape(6 * Cout), r=next_states[hoff:hoff + 6 * Cout])
    acc = None
    for k in range(7):
        src = xcat[k:k + T, :]                   # [T,32] bf16
        wk = ax.dsl.load(head_w[k:k + 1, :]).reshape(1, Cout)
        prod = ax.dsl.mul(src, wk, output_dtype=ax.fp32)
        part = ax.dsl.sum(prod, dim=-1, keepdim=False, output_dtype=ax.fp32)  # [T]
        acc = part if acc is None else ax.dsl.add(acc, part, output_dtype=ax.fp32)
    hb = ax.dsl.load(head_b).reshape(1)
    y_bf = _bf(ax.dsl.add(acc, _f32(hb), output_dtype=ax.fp32))
    ax.dsl.store(_f32(y_bf), r=pcm)
    ax.dsl.store(x2, r=out_x)
    return pcm, out_x, next_states


def state_size(stage: int) -> int:
    if stage == 0:
        return 6 * 64 + 8 * 6 * 2048
    Cout = DIMS[stage]; stride = RATIOS[stage - 1]; depth = DEPTHS[stage]
    n = stride * Cout + depth * 6 * Cout
    if stage == 6:
        n += 6 * Cout
    return n


def make_args(stage: int):
    """Return (names, torch dummy tensors) matching the stage kernel signature."""
    names = []
    def add(name, shape, dtype):
        names.append((name, shape, dtype))
    if stage == 0:
        C = 2048; depth = 8
        add("latent", (1, 64), torch.float32)
        add("states", (state_size(0),), torch.bfloat16)
        add("stem_w", (2048, 448), torch.bfloat16)
        add("stem_b", (2048,), torch.bfloat16)
        add("fc1_w", (depth * 4 * C, C), torch.bfloat16)
        add("fc2_w", (depth * C, 4 * C), torch.bfloat16)
        add("norm_w", (depth, C), torch.bfloat16)
        add("conv_w", (depth, 7, C), torch.bfloat16)
        add("conv_b", (depth, C), torch.bfloat16)
        add("gamma", (depth, C), torch.bfloat16)
        add("ffn_norm_w", (depth, C), torch.bfloat16)
        add("ffn_gamma", (depth, C), torch.bfloat16)
        add("fc1_b", (depth, 4 * C), torch.bfloat16)
        add("fc2_b", (depth, C), torch.bfloat16)
        add("out_x", (1, C), torch.bfloat16)
        add("next_states", (state_size(0),), torch.bfloat16)
    else:
        Cin, Cout = DIMS[stage - 1], DIMS[stage]
        T = TS[stage]; depth = DEPTHS[stage]
        add("x", (TS[stage - 1], Cin), torch.bfloat16)
        add("states", (state_size(stage),), torch.bfloat16)
        stride = RATIOS[stage - 1]
        add("up_w", (2 * stride * Cout, Cin), torch.bfloat16)
        add("up_b", (Cout,), torch.bfloat16)
        add("fc1_w", (depth * 4 * Cout, Cout), torch.bfloat16)
        add("fc2_w", (depth * Cout, 4 * Cout), torch.bfloat16)
        add("norm_w", (depth, Cout), torch.bfloat16)
        add("conv_w", (depth, 7, Cout), torch.bfloat16)
        add("conv_b", (depth, Cout), torch.bfloat16)
        add("gamma", (depth, Cout), torch.bfloat16)
        add("ffn_norm_w", (depth, Cout), torch.bfloat16)
        add("ffn_gamma", (depth, Cout), torch.bfloat16)
        add("fc1_b", (depth, 4 * Cout), torch.bfloat16)
        add("fc2_b", (depth, Cout), torch.bfloat16)
        if stage == 6:
            add("head_w", (7, Cout), torch.bfloat16)
            add("head_b", (1,), torch.bfloat16)
            add("pcm", (3200,), torch.float32)
        add("out_x", (T, Cout), torch.bfloat16)
        add("next_states", (state_size(stage),), torch.bfloat16)
    return [n for n, _, _ in names], [torch.zeros(sh, dtype=dt) for _, sh, dt in names]


def build_stage(stage: int, out_dir: str, run_mode: str = "CRUN"):
    os.environ.setdefault("RUN_MODE", run_mode)
    ax.init(chip_num=1)
    if stage == 0:
        fn = stage0_kernel
    elif stage == 6:
        fn = stage6_kernel
    else:
        fn = make_stage_mid_kernel(stage, f"stage{stage}_kernel")
    names, vals = make_args(stage)
    out = Path(out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    k = ax.builder(run_mode=ax.RunMode(run_mode), enable_cache=True, unique_axmodel=True,
                   cache_path=str(out / "cache"), dump_path=str(out / "artifacts"))(fn)
    print(f"compiling decoder stage{stage} ({len(vals)} inputs) ...", flush=True)
    path = k[1].compile(*vals)
    dst = out / f"decoder_stage{stage}_bf16_npu1.axmodel"
    shutil.copy(path, dst)
    print("wrote", dst, os.path.getsize(dst), "bytes (source", path, ")", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=range(7))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out_decoder"))
    ap.add_argument("--run-mode", default="CRUN")
    args = ap.parse_args()
    build_stage(args.stage, args.out, args.run_mode)


if __name__ == "__main__":
    main()
