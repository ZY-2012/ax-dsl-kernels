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

## MXFP8 backbone (2026-12-13)

Status: the full path is built and validated on the board. `kernels_mx8/` is the delivered
kernel set: the MXFP8 prefill256 (`cad0db3d6`), the MXFP8 `group16` decode (`7913a0599`,
build check `out cos 1.000000`, K cache 0.999988, GDN state 0.999829), the MXFP8 output head and
a generated `manifest.json` (`convert: mxfp8`, no `p4` pack; the adapter fills `*_scale2` with 1
and `_zeropoint_` with 0).

MXFP4 is unusable for the Haru decoder path even though the text logits survive: on the golden
`train01` trace the hidden cos is 0.579 (MXFP4) vs 0.982 (MXFP8) and the MeanFlow+codec audio is
garbage vs cos 0.998. Build the body (prefill and decode group) in MXFP8.

Build (the group, from `models/haru` with the 791 DSL):

```sh
MODEL=$PWD/hf_text PYTHONPATH=/path/to/npu-codebase-791/axnn:$PWD/src \
KVL=cell BC=256 CORES=4 WFMT=mx8 BLOCK=1 BANKS=1 KSTRIDE=1 KVX=1 DEC_SPLIT=1 \
LMAX=16384 STEPS=1 G=16 KPFX=qwen35_4b DUMP=$PWD/src/build_mx8 \
  python src/q35_group.py $PWD/kernels_mx8/group
```

The prefill (`prefill/build.py`, `WFMT4=0`, `MODEL=hf_text` with a `text_config` config.json
and the HF `model.safetensors` symlinked).

**State pool order**: `prefill/build.py` used to stack the delta-net state pool block-major
(`3b+p`). The release prefill (`check.py`) and the adapter's `ord[]` use phase-major (`p*8+b`).
The compiled kernel is internally consistent either way (the prompt hidden is fine), but the
prefill -> decode-group handoff then reads the wrong recurrent state and the first frames
collapse (hidden cos ~0.06, then ~0.8). `build.py` is fixed to phase-major; rebuild the prefill
after touching it.

`hf_text` is a small directory with the text `config.json` (from `cfg/`) and
`model.safetensors` symlinked to the Haru checkpoint; `q35_step.Weights` was extended to accept
the Haru `lm.` key prefix.

## BF16 backbone (2026-12-15)

The BF16 LM path replaces the MXFP8 body for traces where MXFP8 hidden error is amplified
(see the GPTQ/MXFP8 experiments). It uses the BF16 prefill kernel (all weight banks are BF16,
no MX scales; `w_pre` fused pre-projection bank) and a BF16 decode group (`src/q35_group_bf16.py`,
weights read from the BF16 prefill banks via `k_b*` inputs, packs only norms + conv).

Files: `src/q35_group_bf16.py`, `kernels_bf16/manifest.json`,
`kernels_bf16/qwen35_4b_group16_gggagggagggaggga_bf16_kvc_c16384_npu4.layout`
(axmodels are ignored by git; build outputs `qwen35_4b_prefill256_bf16_kvc_c16384_npu4.axmodel`
and `qwen35_4b_group16_gggagggagggaggga_bf16_kvc_c16384_npu4.axmodel`, plus the MXFP8 lm_head).

Build decode group:

```sh
cd models/haru/src
MODEL=$PWD/../hf_text PYTHONPATH=$PWD KVL=cell BC=256 CORES=4 WFMT=bf16 DEC_SPLIT=1 \
LMAX=16384 STEPS=1 G=16 FIRST=0 KPFX=qwen35_4b DUMP=/tmp/grp_bf16 \
  python3 q35_group_bf16.py ../../kernels_bf16
```

The prefill is built with the patched sgl kernels (`w_pre`, BF16 MLP/attention scale-less paths)
in `npu-codebase-cad`; the adapter uses `gdn_bank` BF16 banks and `GGML_AXERA_PREFILL_ONLY=1`
for bring-up. The manifest is generated from the BF16 prefill/group IO with the MX8 head entry.


## BF16 audio modules (2026-12-17)

New single-core BF16 ax-dsl kernels for the Haru audio feedback path (meanflow and the two
AudioProjectors), replacing the Pulsar2 U16/S8 audio models which limited closed-loop accuracy:

- `audio/meanflow_bf16.py`: MeanFlow head (cond/latent projections, 4 adaLN FFN layers, final proj)
  with all weights as runtime BF16 inputs; `audio/gen_meanflow_pack.py` converts the original
  `head_weights.npz` / HF weights into `<input_name>.bin` pack files plus the precomputed scalar
  embedding (`scalar.f32`). Board latent cos 0.999948 vs host (previous U16/S8: 0.9909), 10.9 ms/frame.
- `audio/projector_bf16.py`: generic AudioProjector (fc1 64->2560 + bias, RMSNorm 1e-6, fc2 2560->2560
  + bias); `audio/gen_projector_pack.py` extracts `user_audio_proj` / `model_audio_proj` from
  `haru-aux-bf16.gguf`. Board cos 0.999999 (previous model projector 0.999858), 0.57 ms/frame.
- `src/q35_group_bf16.py`: added `COMPILE_ONLY=1` compile-only path (skips CRUN simulation) and
  the Qwen3_5RMSNorm FP32-square/weight-multiply rounding variant (compiled kernel unchanged in md5).

Packs are loaded once by `tools/haru/haru-session.cpp --mf-pack/--up-pack/--mp-pack`; dynamic inputs
(hidden/noise/latent) are excluded from pack loading and flushed per call. The pack loader also
performs one warm-up call (first NPU call after load can be incomplete).


## BF16 VibeVoice decoder (2026-12-17)

`audio/decoder_bf16.py` + `audio/gen_decoder_pack.py` implement the Haru VibeVoice decoder as seven
staged single-core BF16 ax-dsl kernels (stage0 stem+8 blocks @2048; stages1-5 up+3 blocks @1024/512/256/128/64;
stage6 up+3 blocks @32 + head conv 32->1). Weights are runtime BF16 packs generated from the original
HF `model.safetensors`; states are flat BF16 time-major buffers owned by the runner.

Single-frame board golden: PCM cos 0.999858 / SNR 35.41 dB. Streaming vs host trace decoder PCM:
- daily02 (66 frames): cos 0.999936 / SNR 38.89 dB, min frame 0.999647
- daily06 (66 frames): cos 0.999957 / SNR 40.69 dB, min frame 0.998057
- tr_01_t03 (72 frames): cos 0.999940 / SNR 39.21 dB, min frame 0.998978
Single-frame latency ~14.6 ms (stage0 8.8 ms, stages1-6 <1 ms each) on one core.
`tools/haru/haru-session.cpp --dec-models <dir> --dec-pack <pack_root>` selects this decoder.
