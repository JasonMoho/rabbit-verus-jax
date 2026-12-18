#!/usr/bin/env bash
# Drop-in replacement for upstream `WMass/rabbit/setup.sh` (ZERO TensorFlow).

SCRIPT_FILE_REL_PATH="${BASH_SOURCE[0]:-${(%):-%N}}"
RABBIT_BASE="$(cd "$(dirname "${SCRIPT_FILE_REL_PATH}")" && pwd)"
export RABBIT_BASE="$(readlink -f "${RABBIT_BASE}" 2>/dev/null || echo "${RABBIT_BASE}")"

export PYTHONPATH="${RABBIT_BASE}:${PYTHONPATH:-}"
export PATH="${RABBIT_BASE}/bin:${PATH:-}"

# Prevent JAX from baking multi-GB closed-over constants into compiled XLA
# executables, avoid upfront 75% BFC VRAM preallocation starving CUBIN loads,
# and disable GPU GEMM autotune redzone buffer copies on 32 GB V100 GPUs.
export JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS="${JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-platform}"
if [[ "${XLA_FLAGS:-}" != *"xla_gpu_autotune_level"* ]]; then
  export XLA_FLAGS="${XLA_FLAGS:+${XLA_FLAGS} }--xla_gpu_autotune_level=0"
fi

echo "Created environment variable RABBIT_BASE=${RABBIT_BASE} (pure-JAX / Verus drop-in, 0 TF)"
