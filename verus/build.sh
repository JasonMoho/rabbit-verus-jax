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
OUT_PY="${1:-${SCRIPT_DIR}/../rabbit_jax/_verified_kernels.py}"
MODE="${2:---out}"
OUT_DIR="$(dirname "${OUT_PY}")"
DISPATCH_PY="${OUT_DIR}/_verified_dispatch.py"
DISPATCH_MODE="${MODE}-dispatch"

echo "[verus] Verifying Rabbit IR + proofs + dispatch + VRAM budget and compiling ${BIN_PATH}..."
verus --compile -O -o "${BIN_PATH}" "${SCRIPT_DIR}/src/main.rs"

echo "[verus] Running ${BIN_PATH} ${MODE} ${OUT_PY}..."
"${BIN_PATH}" "${MODE}" "${OUT_PY}"

echo "[verus] Running ${BIN_PATH} ${DISPATCH_MODE} ${DISPATCH_PY}..."
"${BIN_PATH}" "${DISPATCH_MODE}" "${DISPATCH_PY}"
