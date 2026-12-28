#!/usr/bin/env bash
# Read-only probe for AMD Ryzen AI MAX 395 inference environments.
# Works on Linux/ROCm hosts and degrades gracefully on other systems.
# Usage: bash probe_395.sh
set -u

have() { command -v "$1" >/dev/null 2>&1; }

section() { printf '\n== %s ==\n' "$1"; }
kv() { printf '%-28s %s\n' "$1" "$2"; }

section "host"
kv "date" "$(date -Is 2>/dev/null || date)"
kv "hostname" "$(hostname 2>/dev/null || echo unknown)"
kv "kernel" "$(uname -sr 2>/dev/null || echo unknown)"
if [ -r /etc/os-release ]; then
  kv "os" "$(grep -E '^PRETTY_NAME=' /etc/os-release | cut -d= -f2- | tr -d '"')"
fi

section "cpu"
if have lscpu; then
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)' || true
elif have sysctl; then
  sysctl -n machdep.cpu.brand_string 2>/dev/null || true
  kv "logical cpus" "$(sysctl -n hw.logicalcpu 2>/dev/null || echo unknown)"
else
  kv "cpu" "unknown (lscpu/sysctl missing)"
fi

section "memory"
if [ -r /proc/meminfo ]; then
  grep -E '^(MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo || true
elif have vm_stat; then
  vm_stat | head -6 || true
fi
if have free; then free -h 2>/dev/null || true; fi

section "devices"
for d in /dev/kfd /dev/accel/accel0 /dev/dri; do
  if [ -e "$d" ]; then
    ls -ld "$d" 2>/dev/null || true
    [ -d "$d" ] && ls -l "$d" 2>/dev/null | head -10 || true
  else
    kv "missing device" "$d"
  fi
done
if have lspci; then
  lspci 2>/dev/null | grep -Ei 'vga|display|3d|processing accel' || true
fi

section "drm / vram"
for f in /sys/class/drm/card*/device/mem_info_vram_total /sys/class/drm/card*/device/mem_info_vram_used; do
  [ -r "$f" ] || continue
  printf '%s = %s\n' "$f" "$(cat "$f" 2>/dev/null)"
done

section "rocm"
if have hipconfig; then hipconfig --version 2>/dev/null || true; printf '\n'; else kv "hipconfig" "missing"; fi
if have hipcc; then hipcc --version 2>/dev/null | head -5 || true; else kv "hipcc" "missing"; fi
if have rocminfo; then
  rocminfo 2>/dev/null | grep -E '^  Name:|gfx[0-9a-z]+' | head -12 || true
else
  kv "rocminfo" "missing"
fi
if have rocm-smi; then
  rocm-smi --showproductname 2>/dev/null | head -12 || true
else
  kv "rocm-smi" "missing"
fi

section "npu / xrt"
if have xrt-smi; then xrt-smi --version 2>/dev/null || true; else kv "xrt-smi" "missing"; fi
if have xbutil; then xbutil --version 2>/dev/null || true; else kv "xbutil" "missing"; fi
if [ -d /opt/xilinx/xrt ]; then
  kv "xrt dir" "/opt/xilinx/xrt present"
fi
if have python3; then
  python3 - <<'PY' 2>/dev/null || true
try:
    import pyxrt
    print("pyxrt import: ok")
except Exception as e:
    print("pyxrt import: unavailable (%s)" % type(e).__name__)
PY
fi

section "pytorch"
if have python3; then
  python3 - <<'PY' 2>/dev/null || true
try:
    import torch
    print("torch:", torch.__version__)
    print("torch.version.hip:", getattr(torch.version, "hip", None))
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        try:
            print("device:", torch.cuda.get_device_name(0))
            print("device count:", torch.cuda.device_count())
        except Exception as e:
            print("device query failed:", type(e).__name__)
except Exception as e:
    print("torch unavailable:", type(e).__name__)
PY
else
  kv "python3" "missing"
fi

section "container / limits"
[ -e /.dockerenv ] && kv "docker" "inside container" || kv "docker" "not detected"
if [ -r /sys/fs/cgroup/memory.max ]; then
  kv "cgroup memory.max" "$(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
  [ -r /sys/fs/cgroup/memory.current ] && kv "cgroup memory.current" "$(cat /sys/fs/cgroup/memory.current 2>/dev/null)"
elif [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
  kv "cgroup memory.limit" "$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)"
fi
if have ulimit; then
  kv "ulimit -l (memlock KB)" "$(ulimit -l 2>/dev/null || echo unknown)"
fi

section "optional tools"
for t in rocm-bandwidth-test hipBandwidthTest amd-smi; do
  if have "$t"; then kv "$t" "present"; else kv "$t" "missing"; fi
done
echo
echo "probe complete (read-only). Verify measured bandwidth/peaks with microbenchmarks."
