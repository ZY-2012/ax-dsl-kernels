#!/usr/bin/env python3
"""Extract Haru VibeVoice decoder weights from the original HF safetensors into per-stage
raw BF16 packs for the staged BF16 ax-dsl decoder kernels.

Stage layout (time-major x [T, C] BF16, states flat BF16):
  stage0: stem conv (latent->2048, T=1) + 8 blocks @2048
  stage1: up0 (2048->1024 stride8) + 3 blocks @1024 (T=8)
  stage2: up1 (1024->512 stride5) + 3 blocks @512 (T=40)
  stage3: up2 (512->256 stride5) + 3 blocks @256 (T=200)
  stage4: up3 (256->128 stride4) + 3 blocks @128 (T=800)
  stage5: up4 (128->64 stride2) + 3 blocks @64 (T=1600)
  stage6: up5 (64->32 stride2) + 3 blocks @32 (T=3200) + head conv (32->1)

Weights are stacked across blocks to keep kernel IO small:
  fc1_w [depth*4C, C], fc2_w [depth*C, 4C], fc1_b [depth,4C], fc2_b [depth,C],
  norm_w/conv_b/gamma/ffn_norm_w/ffn_gamma [depth,C], conv_w [depth,7,C] (tap,channel).
ConvTranspose up_w is packed as [2*stride*Cout, Cin] rows [tap*Cout + co].
Head conv is packed as head_w [7,32] rows [tap]; head_b [1].
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from safetensors import safe_open

BASE_C = 32
RATIOS = [8, 5, 5, 4, 2, 2]
DEPTHS = [8, 3, 3, 3, 3, 3, 3]
DIMS = [BASE_C << (6 - i) for i in range(7)]  # 2048..32


def raw_bf16(out: Path, meta: dict, name: str, t: torch.Tensor):
    t = t.detach().cpu().to(torch.bfloat16).contiguous()
    raw = t.view(torch.uint16).numpy().astype("<u2").tobytes()
    (out / f"{name}.bin").write_bytes(raw)
    meta[name] = {"shape": list(t.shape), "bytes": len(raw)}


def write_blocks(f, out: Path, meta: dict, stage: int):
    depth = DEPTHS[stage]
    p = f"codec.decoder.stages.{stage}."
    raw_bf16(out, meta, "norm_w", torch.stack([f.get_tensor(f"{p}{i}.norm.weight") for i in range(depth)]))
    raw_bf16(out, meta, "conv_w", torch.stack([
        f.get_tensor(f"{p}{i}.conv.weight").squeeze(1).transpose(0, 1) for i in range(depth)]))
    raw_bf16(out, meta, "conv_b", torch.stack([f.get_tensor(f"{p}{i}.conv.bias") for i in range(depth)]))
    raw_bf16(out, meta, "gamma", torch.stack([f.get_tensor(f"{p}{i}.gamma") for i in range(depth)]))
    raw_bf16(out, meta, "ffn_norm_w", torch.stack([f.get_tensor(f"{p}{i}.ffn_norm.weight") for i in range(depth)]))
    raw_bf16(out, meta, "ffn_gamma", torch.stack([f.get_tensor(f"{p}{i}.ffn_gamma") for i in range(depth)]))
    raw_bf16(out, meta, "fc1_b", torch.stack([f.get_tensor(f"{p}{i}.fc1.bias") for i in range(depth)]))
    raw_bf16(out, meta, "fc2_b", torch.stack([f.get_tensor(f"{p}{i}.fc2.bias") for i in range(depth)]))
    raw_bf16(out, meta, "fc1_w", torch.cat([f.get_tensor(f"{p}{i}.fc1.weight") for i in range(depth)], dim=0))
    raw_bf16(out, meta, "fc2_w", torch.cat([f.get_tensor(f"{p}{i}.fc2.weight") for i in range(depth)], dim=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", default="/ai_data/AX615/hy/workspace/Magnetar/todos/work/20261202_1655-haru-4b-ax650/origin/Haru-4B/model.safetensors")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "decoder_pack"))
    args = ap.parse_args()
    root = Path(args.out); root.mkdir(parents=True, exist_ok=True)
    manifest = {"dims": DIMS, "ratios": RATIOS, "depths": DEPTHS, "stages": {}}
    with safe_open(args.safetensors, framework="pt", device="cpu") as f:
        # stage0
        out = root / "stage0"; out.mkdir(exist_ok=True); meta = {}
        sw = f.get_tensor("codec.decoder.stem.weight")  # [2048,64,7]
        raw_bf16(out, meta, "stem_w", sw.permute(0, 2, 1).reshape(2048, 64 * 7))
        raw_bf16(out, meta, "stem_b", f.get_tensor("codec.decoder.stem.bias"))
        write_blocks(f, out, meta, 0)
        (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        manifest["stages"]["0"] = {"pack": str(out)}
        # stages 1..6
        for s in range(1, 7):
            out = root / f"stage{s}"; out.mkdir(exist_ok=True); meta = {}
            stride = RATIOS[s - 1]; Cin = DIMS[s - 1]; Cout = DIMS[s]
            up = f.get_tensor(f"codec.decoder.up.{s-1}.weight")  # [Cin,Cout,2s]
            raw_bf16(out, meta, "up_w", up.permute(2, 1, 0).reshape(2 * stride * Cout, Cin))
            raw_bf16(out, meta, "up_b", f.get_tensor(f"codec.decoder.up.{s-1}.bias"))
            write_blocks(f, out, meta, s)
            if s == 6:
                hw = f.get_tensor("codec.decoder.head.weight").reshape(32, 7).transpose(0, 1)  # [7,32]
                raw_bf16(out, meta, "head_w", hw)
                raw_bf16(out, meta, "head_b", f.get_tensor("codec.decoder.head.bias"))
            (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
            manifest["stages"][str(s)] = {"pack": str(out)}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote decoder packs to", root)


if __name__ == "__main__":
    main()
