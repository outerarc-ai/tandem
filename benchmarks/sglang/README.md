# SGLang int8 convrot baseline

SGLang is an external baseline and is **not** bundled in this repository. Use a SGLang build that supports MiniMax-H3-Image int8 convrot checkpoints (`component_weights_paths`, `--config` prompt passing; see the script for the CLI shape).

Required environment variables (or pass flags):

```bash
export SGLANG_MODEL_PATH=/path/to/config          # model config/tokenizer dir
export SGLANG_DIT=/path/to/minimax_h3_image_pruned_int8_convrot.safetensors
export SGLANG_TE=/path/to/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
export SGLANG_VAE=/path/to/minimax_h3_image_vae_fp16.safetensors
export SGLANG_OUT=/path/to/sglang_out
export SGLANG_PYTHONPATH=/path/to/sglang_shadow:/path/to/kitchen   # optional
```

Run the 5-prompt subset (`p01,p03,p08,p15,p20`) with the same seeds/resolutions as the Tandem engine:

```bash
python3 benchmarks/sglang/run_sglang_subset.py \
  --prompts benchmarks/prompts_20.json \
  --subset benchmarks/sglang_subset.json \
  --seeds 42,43,44 --widths 1024,2048 --steps 6 \
  --out-dir runs/sglang --dry-run
# remove --dry-run to execute
```

The script writes a temporary config JSON (same schema as the reference baseline: `component_residency: all=resident`, `minimax_h3_adaln_online: false`, `warmup_mode: off`), invokes `python3 -m sglang.cli.main generate --model-path ... --config ... --output-path ...`, and records wall time, stage times parsed from the log (`te_encode_s`, `denoise_s`, `vae_decode_s`, `generated_s`), and the normalized PNG's sha256/size.

Reference baseline used for the paper: SGLang `0.5.22.dev542+g9f5d87125` (commit `9f5d87125`), Diffusers 0.37.0, image `rocm/sgl-dev:v0.5.21-rocm724-gfx1151-20261008`, comfy-kitchen int8 backend (`SGLANG_PYTHONPATH` includes the SGLang overlay and the comfy-kitchen checkout), profiling disabled. Record the SGLang version/commit, `server_args`/config, host load, and date with every result; compare under the same protocol as the Tandem engine and report medians with full ranges.
