# Haru-4B kernels (AX8860)

Haru-4B is a Qwen3.5-4B text backbone plus a VibeVoice codec, a MeanFlow audio
head and two audio projectors. The backbone is byte-for-byte the stock Qwen3.5-4B
architecture (32 layers, hidden 2560, 16/4 heads, head_dim 256, GDN + full
attention every 4th layer, M-RoPE `[11,11,10]`, vocab 248320, tied embedding), so
this model starts from `models/qwen35_4b/whole` (copied here) and only adds the
audio kernels.

## Status

- LM path (`prefill`, `decode.group`, `lm_head`): reused from Qwen3.5-4B. The
  harness is copied into `src/`, `lm4/`, `prefill/`, `checks/`.
- Codec / MeanFlow / projectors: **to add** (`haru.codec.enc`,
  `haru.codec.dec`, `haru.head`, `haru.proj`). See the design doc in
  `/root/.opencode/plan/haru-ax8860-design.md`.

## LM kernels

The kernels are fetched from `AXERA-TECH/Qwen3.5-4B-AX8860-llama.cpp`
(`kernels/`), and `haru.manifest.json` is the release manifest with `model`
renamed to `haru` and the vision / MTP / verify / top-k roles dropped:

| role | file |
|---|---|
| `prefill` | `qwen35_4b_prefill256_mx4_kvc_c16384_npu4.axmodel` |
| `decode.group` | `qwen35_4b_group16_gggagggagggaggga_mx4_kvc_c16384_npu4.axmodel` |
| `decode.group` layout | `qwen35_4b_group16_gggagggagggaggga_mx4_kvc_c16384_npu4.layout` |
| `lm_head` | `lm_head_combined_n248320_k2560_c4_npu4.axmodel` |

`decode.group` does not expose a `head` input, so the adapter takes the
non-merged path and runs the combined `lm_head` each step. The `mul_mat_mx4`
head is also present for reference. `.axmodel` files are artifacts (gitignored);
`kernels.md5` records the exact bytes.

## Context

`c16384` frames (about 36 minutes at 7.5 frames/s). A longer conversation needs
the prefill/decode rebuilt at `c32768`; the audio kernels do not change.

## Build (LM, for reference)

Prefill:

```sh
source /path/to/sgl_env.sh
cd prefill
MODEL=/path/to/Haru-4B GG=/path/to/haru-text-mxfp4.gguf \
HF=/path/to/Haru-4B FULL=1 RUN_MODE=CRUN PRODUCE=1 \
KNAME=qwen35_4b_prefill256_mx4_kvc_c16384_npu4 nice -n 10 python check.py
```

Decode group (`BANKS=1 KSTRIDE=1`):

```sh
source /path/to/axdsl_env.sh
export PYTHONPATH=$PWD/src
COMMON="QW_RANDOM=0 KVL=cell BC=256 CORES=4 WFMT=mx8 BLOCK=1 BANKS=1 KSTRIDE=1 \
MODEL=/path/to/Haru-4B WFMT4=1 KVX=1 DEC_SPLIT=1 LMAX=16384 STEPS=1 G=16 KPFX=qwen35_4b"
env $COMMON FIRST=0 DUMP=build/dec_actual0/o SAVE_PT=$PWD/build/dec_actual0.pt \
  nice -n 10 python src/q35_group.py build/dec_actual0
```

Output head (`token_embd`, 248320 x 2560):

```sh
cd lm4
GG=/path/to/haru-text-mxfp4.gguf LM_K=2560 OUT=data nice -n 10 python gen_data.py
LM_C=248320 LM_K=2560 CORES=4 nice -n 10 python build_lm4.py 1
```

The GGUF for the NPU path is `haru-text-bf16.gguf` from
`conversion/haru.py`; the adapter converts BF16 to MXFP4 at load.

## Audio kernels (to add)

| role | contents |
|---|---|
| `haru.codec.enc` | VibeVoice encoder: stem, 6 downs, 7 stages (3/3/3/3/3/3/8), head; streaming conv state |
| `haru.codec.dec` | VibeVoice decoder: stem, 6 ConvTransposes, 7 stages (8/3/3/3/3/3/3), head; streaming state |
| `haru.head` | MeanFlow MLP: 4 HeadLayers + 4 scalar embeds + final; 1 step |
| `haru.proj` | AudioProjector: fc1 64->2560, RMSNorm, fc2 2560->2560 |

The weights come from `haru-aux-bf16.gguf` (`tools/haru/convert_aux.py`), all
BF16 runtime inputs. Reference implementations:
`models/qwen3_tts/codec/decoder_kernel.py` (ConvTranspose / ConvNeXt),
`models/qwen3_tts/cp/` (small MLP frame kernel), and the VibeVoice codec in the
Haru repo.

## Checks

Host checks for the LM are the Qwen3.5-4B ones (cos >= 0.999 per row). The audio
kernels need their own CRUN checks against `haru/haru/models/vibevoice_codec.py`
and `meanflow_head.py` (per-frame latent / audio cos >= 0.999).
