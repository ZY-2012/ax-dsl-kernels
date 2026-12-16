#!/usr/bin/env python3
"""Haru AudioProjector (latent 64 -> hidden 2560 -> hidden 2560) as a single-core
BF16 ax-dsl kernel: fc1 (with bias) -> RMSNorm(eps=1e-6) -> fc2 (with bias).

Inputs: latent f32 [1,64]; fc1_w bf16 [2560,64]; fc1_b bf16 [2560]; norm_w bf16 [2560];
        fc2_w bf16 [2560,2560]; fc2_b bf16 [2560]. Output: embedding f32 [1,2560].

Usage: python3 projector_bf16.py [--out DIR]
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
import axnn.dsl as ax
from axnn.dsl.kernels.utils.linear import linear
from axnn.dsl.kernels.utils.rmsnorm import rmsnorm_sqrt

H = 2560
LAT = 64
EPS = 1e-6


def otile(cols: int) -> int:
    return max(16, min(256, (512 * 1024) // (cols * 2)))


def proj(x, w, name):
    return linear(x, w, None, name, output_dtype=ax.fp32, oc_tile_size=otile(w.shape[1]))


def _bf(x):
    return ax.dsl.cast(x, dtype=ax.bf16)


def _f32(x):
    return ax.dsl.cast(x, dtype=ax.fp32)


def projector_kernel(latent, fc1_w, fc1_b, norm_w, fc2_w, fc2_b, embedding):
    x = _bf(ax.dsl.load(latent).reshape(1, LAT))
    y = proj(x, fc1_w, "fc1")
    y = ax.dsl.add(y, _f32(ax.dsl.load(fc1_b).reshape(1, H)), output_dtype=ax.fp32)
    yb = _bf(y)
    nw = _f32(ax.dsl.load(norm_w).reshape(1, H))
    den = rmsnorm_sqrt(yb, eps=EPS)
    yn = ax.dsl.mul(ax.dsl.div(_f32(yb), den, output_dtype=ax.fp32), nw, output_dtype=ax.fp32)
    z = proj(_bf(yn), fc2_w, "fc2")
    out = ax.dsl.add(z, _f32(ax.dsl.load(fc2_b).reshape(1, H)), output_dtype=ax.fp32)
    ax.dsl.store(out, r=embedding)
    return embedding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out_projector"))
    ap.add_argument("--name", default="haru_projector_bf16_npu1")
    ap.add_argument("--run-mode", default="CRUN")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RUN_MODE", args.run_mode)
    ax.init(chip_num=1)
    names = ["latent", "fc1_w", "fc1_b", "norm_w", "fc2_w", "fc2_b", "embedding"]
    shapes = [(1, LAT), (H, LAT), (H,), (H,), (H, H), (H,), (1, H)]
    vals = [torch.zeros(sh, dtype=torch.float32 if n in ("latent", "embedding") else torch.bfloat16)
            for n, sh in zip(names, shapes)]
    fn = ax.builder(run_mode=ax.RunMode(args.run_mode), enable_cache=True, unique_axmodel=True,
                    cache_path=str(out / "cache"), dump_path=str(out / "artifacts"))(projector_kernel)
    print("compiling projector ...", flush=True)
    path = fn[1].compile(*vals)
    dst = out / f"{args.name}.axmodel"
    shutil.copy(path, dst)
    print("wrote", dst, os.path.getsize(dst), "bytes")


if __name__ == "__main__":
    main()
