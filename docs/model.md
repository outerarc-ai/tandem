# Model Files and License

This repository and the accompanying paper study the **Comfy-Org W8A8 ConvRot quantized** MiniMax-H3-Image checkpoint: the DiT and TE use int8 weights and int8 activations with 256-way Hadamard rotation and per-channel scales, while the VAE uses fp16 weights. We do not evaluate the bf16 checkpoint, and all quality numbers compare against SGLang int8 on the same quantized weights.

## What is needed

| Input | Description | Path in ModelScope package |
|---|---|---|
| DiT | W8A8 ConvRot int8, 256B aligned pack (20,979,363,072 B) | `diffusion_models/dit_aligned.safetensors` |
| TE | W8A8 ConvRot int8, 256B aligned pack (27,141,409,280 B) | `text_encoders/te_aligned.safetensors` |
| VAE | fp16 (1,168,505,312 B) | `vae/minimax_h3_image_vae_fp16.safetensors` |
| Config/tokenizer | `configuration.json`, `model_index.json`, `modular_model_index.json`, `pdd_config.json`, `pdd_fused_heads.safetensors`, `processor/`, `scheduler/`, `tokenizer/`, `text_encoder/config.json`, `transformer/config.json`, `vae/config.json` | `config/` |

## ModelScope package

ModelScope package: `sai200711242/MiniMax-H3-Image-Tandem-W8A8-Aligned`
(<https://www.modelscope.cn/models/sai200711242/MiniMax-H3-Image-Tandem-W8A8-Aligned>; public; uploaded 2026-12-31 and verified against `checksums.sha256`, 29/29 files match).

The package includes:
- `LICENSE` — MiniMax-H3-Image Community License Agreement
- `NOTICE` — required attribution notice
- `MODIFICATIONS.md` — prominent notice of modified files (aligned pack)
- `checksums.sha256` — sha256 for all files
- `README.md`, `MODEL_CARD.md`

Verify after download:

```bash
sha256sum -c checksums.sha256        # Linux; macOS: shasum -a 256 -c checksums.sha256
```

## Rebuild aligned pack locally

If you prefer not to download the 48GB pack, download Comfy-Org's `pruned_int8_convrot` weights and repack:

```bash
python3 scripts/pack_aligned.py \
  diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
  dit_aligned.safetensors --align 256
python3 scripts/pack_aligned.py \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  te_aligned.safetensors --align 256
python3 scripts/pack_aligned.py --check dit_aligned.safetensors --align 256
```

Only header/gap padding changes; tensor names, dtypes, shapes and payload bytes are unchanged. **The aligned layout inserts gaps between tensors, so standard safetensors readers reject it** (offsets must be contiguous from 0); it is intended for the Tandem engine. Convert back to a standard contiguous file with:

```bash
python3 scripts/pack_aligned.py --restore dit_aligned.safetensors dit_standard.safetensors
```

## Source and modifications

- Base model: `MiniMaxAI/MiniMax-H3-Image` (Hugging Face) / `MiniMax/MiniMax-H3-Image` (ModelScope)
- Quantized weights: `Comfy-Org/MiniMax-H3-Image` (`pruned_int8_convrot`)
- DiT/TE aligned packs are **modified files** (aligned repack); VAE is unmodified; `config/model_index.json` has a path cleanup (internal absolute path → `MiniMaxAI/MiniMax-H3-Image`), other config files are unmodified copies. Full details and hashes: ModelScope package `MODIFICATIONS.md`.
- Note on the TE config: the upstream `config/text_encoder/config.json` declares `num_hidden_layers: 64` (for the unpruned Qwen3-VL-32B), while the pruned checkpoint contains 50 layers and Tandem uses 50 layers from the checkpoint. The config file is left as an unmodified copy; a standard loader that trusts this field will not load the pruned TE weights.

## License and restrictions (summary)

- License: **MiniMax-H3-Image Community License Agreement** (full text in the ModelScope package `LICENSE`).
- Applicable Territory: worldwide **excluding the European Union, the United Kingdom, the Republic of Korea, and the United States of America**.
- Redistribution within the Applicable Territory requires: a copy of the agreement, prominent notices on modified files, a `NOTICE` file with the required sentence, and recipients bound to at least equally protective terms.
- Hosted Service / API or annualized revenue above 1M USD requires prior written authorization from MiniMax (Section IV).
- Do not use the works or outputs to improve other AI models; do not use/distribute outside the Applicable Territory; follow the Acceptable Use Policy.

This summary is not legal advice. Read the full license before use or redistribution.

## Quality reference

On 2048² / 6 steps / seed 42 / lighthouse prompt:
- Rust engine output vs SGLang int8 output: PSNR 29.42 dB, block median 40.19 dB, 2.73% blocks below 20 dB (high-frequency sensitive blocks).
- Rust raw-int32 runs are bit-identical (lighthouse MD5 `326bea...` across 8 runs: 3 logged runs + 5 earlier); an earlier bf16-output build was also bit-identical across 6 runs but MD5 `d2678d...`. SGLang exhibits two hash clusters (`1bdeb9...` baseline c1–c3 + later validation runs; `6902f189...` profiling run + two earlier runs; inter-cluster PSNR 31.62 dB).
- Dual-engine and iGPU-only outputs are bit-identical (same md5 at 1024² and 2048²; `dual-check` zero mismatches on all four M=512 projection slices); matched-latent 5-prompt subset PSNR vs SGLang int8 is 20.64/22.10 dB mean at 1024²/2048² (block median 24.85/28.95 dB, gradient correlation 0.66/0.59, SSIM 0.769/0.805, LPIPS 0.145/0.171); p20 at 2048² shows larger structural deviations (18.58 dB, SSIM 0.644). Quality is against SGLang int8 only (no bf16 reference).
- See `docs/benchmarks.md` for the full protocol.
