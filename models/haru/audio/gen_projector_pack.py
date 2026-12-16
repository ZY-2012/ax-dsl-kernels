#!/usr/bin/env python3
"""Extract Haru AudioProjector (user/model) weights from haru-aux-bf16.gguf into
raw BF16 input .bin files matching projector_bf16.py's kernel inputs.

Usage: gen_projector_pack.py [--gguf path] [--out-root dir]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BIN = "/ai_data/AX615/hy/workspace/ax8860/workspace/gguf/haru-aux-bf16.gguf"


def load_gguf_bf16(path: str, names: list[str]):
    import sys
    sys.path.insert(0, "/ai_data/AX615/hy/workspace/ax8860/llama.cpp/gguf-py")
    from gguf import GGUFReader
    r = GGUFReader(path)
    td = {t.name: t for t in r.tensors}
    out = {}
    for name in names:
        t = td[name]
        raw = bytes(t.data)
        # GGUF BF16 (type 30): reshape raw as little-endian uint16 -> float32
        a = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        a = a.view(np.float32)
        out[name] = a.reshape(list(reversed(t.shape)))
    return out


def write_bf16(out: Path, meta: dict, name: str, arr: np.ndarray):
    t = np.ascontiguousarray(arr.astype(np.float32))
    # numpy has no bfloat16: use torch
    import torch
    tb = torch.from_numpy(t).to(torch.bfloat16)
    raw = tb.view(torch.uint16).numpy().astype("<u2").tobytes()
    (out / f"{name}.bin").write_bytes(raw)
    meta[name] = {"dtype": "bf16", "shape": list(arr.shape), "bytes": len(raw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=BIN)
    ap.add_argument("--out-root", default=str(Path(__file__).resolve().parent / "projector_pack"))
    args = ap.parse_args()
    root = Path(args.out_root)
    for kind, prefix in (("user", "user_audio_proj"), ("model", "model_audio_proj")):
        out = root / kind
        out.mkdir(parents=True, exist_ok=True)
        names = [f"{prefix}.{s}" for s in ("fc1.weight", "fc1.bias", "norm.weight", "fc2.weight", "fc2.bias")]
        w = load_gguf_bf16(args.gguf, names)
        meta = {}
        write_bf16(out, meta, "fc1_w", w[names[0]])
        write_bf16(out, meta, "fc1_b", w[names[1]])
        write_bf16(out, meta, "norm_w", w[names[2]])
        write_bf16(out, meta, "fc2_w", w[names[3]])
        write_bf16(out, meta, "fc2_b", w[names[4]])
        (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print("wrote", out, {k: v["shape"] for k, v in meta.items()})


if __name__ == "__main__":
    main()
