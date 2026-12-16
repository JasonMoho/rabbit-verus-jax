#!/usr/bin/env bash
# Drop-in replacement for upstream `WMass/rabbit/setup.sh` (ZERO TensorFlow).

SCRIPT_FILE_REL_PATH="${BASH_SOURCE[0]:-${(%):-%N}}"
RABBIT_BASE="$(cd "$(dirname "${SCRIPT_FILE_REL_PATH}")" && pwd)"
export RABBIT_BASE="$(readlink -f "${RABBIT_BASE}" 2>/dev/null || echo "${RABBIT_BASE}")"

export PYTHONPATH="${RABBIT_BASE}:${PYTHONPATH:-}"
export PATH="${RABBIT_BASE}/bin:${PATH:-}"

echo "Created environment variable RABBIT_BASE=${RABBIT_BASE} (pure-JAX / Verus drop-in, 0 TF)"
