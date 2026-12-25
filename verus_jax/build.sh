#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"

for p in \
  "${HOME}/.local/verus/verus-arm64-macos" \
  "${HOME}/.local/verus/verus-x86-linux" \
  "/opt/homebrew/bin" \
  "${HOME}/.rustup/toolchains/1.100.1-aarch64-apple-darwin/bin" \
  "${HOME}/.rustup/toolchains/1.100.1-x86_64-unknown-linux-gnu/bin"; do
  if [ -d "${p}" ]; then
    export PATH="${p}:${PATH}"
  fi
done

BIN_PATH="${BUILD_DIR}/emit_rabbit_jax"
if [ -d "${SCRIPT_DIR}/../rabbit_jax" ]; then
  DEFAULT_OUT="${SCRIPT_DIR}/../rabbit_jax/_verified_kernels.py"
else
  DEFAULT_OUT="${SCRIPT_DIR}/../python/rabbit_jax/_verified_kernels.py"
fi
if [ "${1:-}" = "--check" ] || [ "${1:-}" = "--out" ]; then
  MODE="$1"
  OUT_PY="${2:-${DEFAULT_OUT}}"
else
  OUT_PY="${1:-${DEFAULT_OUT}}"
  MODE="${2:---out}"
fi

echo "[verus_jax] Verifying Rabbit IR + proofs and compiling ${BIN_PATH}..."
verus --compile -O -o "${BIN_PATH}" "${SCRIPT_DIR}/src/main.rs"

echo "[verus_jax] Running ${BIN_PATH} ${MODE} ${OUT_PY}..."
"${BIN_PATH}" "${MODE}" "${OUT_PY}"
