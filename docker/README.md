# Container Notes

The development/benchmark environment used a ROCm 7.x container with:
- `/dev/kfd`, `/dev/dri` (iGPU/HIP)
- `/dev/accel/accel0` (XDNA2 NPU, optional for iGPU-only)
- `--ipc=host` and `--ulimit memlock=-1` (pinned/host-registered memory, XRT userptr)
- XRT + IRON + AIE toolchain installed separately for NPU builds

The development image tag was `rocm/sgl-dev:v0.5.21-rocm724-gfx1151-20261008` (may not be publicly available); use any ROCm 7.x image with `hipcc`/`rocwmma` and install Rust, Python, XRT, and IRON.

Example (adjust mounts/paths):

```bash
docker run --rm -it \
  --device /dev/kfd --device /dev/dri \
  --device /dev/accel/accel0 \
  --ipc=host --ulimit memlock=-1 \
  -v "$PWD":/workspace/tandem \
  -v /path/to/models:/models \
  -w /workspace/tandem \
  <rocm-7.x-image> bash
```

See `run.sh` for a template. Do not use `--privileged` unless required by your driver setup.

## Python packages

- `numpy`, `Pillow` (quality metrics / analysis)
- optional: `scikit-image` (SSIM), `torch` + `lpips` (LPIPS)
- for NPU builds: IRON + AIE toolchain (see `npu/README.md`)
- install extra packages with pinned versions and `--no-deps` when they could pull a CUDA torch; verify `torch.__version__` still contains `+rocm` after any install.
