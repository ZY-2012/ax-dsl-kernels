#!/usr/bin/env python3
"""Convert Haru MeanFlow head weights (head_weights.npz) into the raw-binary pack
used by the AX8860 ax-dsl MeanFlow kernel + a small host test.

Outputs one <input_name>.bin per non-dynamic kernel input (raw little-endian;
BF16 = 2 bytes, F32 = 4 bytes), scalar.f32 [1,2560] (precomputed scalar embedding
for t=0, dt=7, h=1, guidance=1.5), and meta.json describing each file.

Usage: gen_meanflow_pack.py [--npz path] [--out dir]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def silu(x):
    return x / (1.0 + np.exp(-x))


def scalar_embed(z, prefix, value):
    half = 128
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    args = np.float32(value) * freqs
    feat = np.concatenate([np.cos(args), np.sin(args)]).astype(np.float32)  # [256]
    fc1 = z[prefix + ".fc1.weight"]  # [2560, 256]
    fc2 = z[prefix + ".fc2.weight"]  # [2560, 2560]
    return (silu(feat @ fc1.T) @ fc2.T).astype(np.float32)


def write_tensor(out: Path, meta: dict, name: str, arr: np.ndarray, dtype: str):
    if dtype == "bf16":
        t = torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32))).to(torch.bfloat16)
        raw = t.view(torch.uint16).numpy().astype("<u2").tobytes()
        shape = list(t.shape)
    elif dtype == "f32":
        arr = np.ascontiguousarray(arr.astype(np.float32))
        raw = arr.astype("<f4").tobytes()
        shape = list(arr.shape)
    else:
        raise ValueError(dtype)
    (out / f"{name}.bin").write_bytes(raw)
    meta[name] = {"dtype": dtype, "shape": shape, "bytes": len(raw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/ai_data/AX615/hy/workspace/Magnetar/todos/work/20261202_1655-haru-4b-ax650/cache/head_weights.npz")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "meanflow_pack"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(args.npz, mmap_mode="r")
    meta = {}

    # scalar embedding for the fixed session setting: t=0, dt=7, h=1, guidance=1.5
    omega = 1.0 - 1.0 / 1.5
    scalar = (scalar_embed(z, "head.t_embed", 0.0) + scalar_embed(z, "head.dt_embed", 7.0)
              + scalar_embed(z, "head.h_embed", 1.0) + scalar_embed(z, "head.omega_embed", omega))
    write_tensor(out, meta, "scalar", scalar.reshape(1, 2560), "f32")
    write_tensor(out, meta, "cond_w", np.array(z["head.cond_proj.weight"]), "bf16")
    write_tensor(out, meta, "latent_w", np.array(z["head.latent_proj.weight"]), "bf16")
    for i in range(4):
        p = f"head.layers.{i}."
        write_tensor(out, meta, f"ln{i}", np.array(z[p + "norm.weight"]), "f32")
        write_tensor(out, meta, f"ada{i}", np.array(z[p + "ada.weight"]), "bf16")
        write_tensor(out, meta, f"gate{i}", np.array(z[p + "ffn.gate_proj.weight"]), "bf16")
        write_tensor(out, meta, f"up{i}", np.array(z[p + "ffn.up_proj.weight"]), "bf16")
        write_tensor(out, meta, f"down{i}", np.array(z[p + "ffn.down_proj.weight"]), "bf16")
    write_tensor(out, meta, "fada", np.array(z["head.final.ada.weight"]), "bf16")
    write_tensor(out, meta, "fproj", np.array(z["head.final.proj.weight"]), "bf16")
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {len(meta)} tensors to {out}")
    print("scalar norm", float(np.linalg.norm(scalar)))


if __name__ == "__main__":
    main()
