#!/usr/bin/env bash
# Generic environment setup for the Tandem engine.
# Override H3_XRT_DIR / H3_ENGINE / H3_BUILD as needed.
# Note: do not enable `set -u` here; this file is sourced into interactive shells.
export H3_XRT_DIR="${H3_XRT_DIR:-/opt/xilinx/xrt}"
export LD_LIBRARY_PATH="${H3_XRT_DIR}/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
export H3_ENGINE="${H3_ENGINE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ -f "${H3_XRT_DIR}/setup.sh" ]; then
  # shellcheck disable=SC1091
  source "${H3_XRT_DIR}/setup.sh" >/dev/null 2>&1 || true
fi
