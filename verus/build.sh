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
UNAME_S="$(uname -s)"
if [ "${UNAME_S}" = "Darwin" ]; then
  LIB_EXT="dylib"
else
  LIB_EXT="so"
fi
LIB_PATH="${BUILD_DIR}/librabbit_verus.${LIB_EXT}"
DEFAULT_OUT="${SCRIPT_DIR}/../rabbit_jax/_verified_kernels.py"
if [ "${1:-}" = "--check" ] || [ "${1:-}" = "--out" ]; then
  MODE="$1"
  OUT_PY="${2:-${DEFAULT_OUT}}"
else
  OUT_PY="${1:-${DEFAULT_OUT}}"
  MODE="${2:---out}"
fi
OUT_DIR="$(dirname "${OUT_PY}")"
DISPATCH_PY="${OUT_DIR}/_verified_dispatch.py"
DISPATCH_MODE="${MODE}-dispatch"

echo "[verus] Verifying Rabbit IR + proofs + emitter + dispatch + VRAM budget + preprocessing -> ${BIN_PATH}..."
verus --compile -O -o "${BIN_PATH}" "${SCRIPT_DIR}/src/main.rs"

echo "[verus] Verifying & compiling native Verus C-ABI preprocessing library -> ${LIB_PATH}..."
verus --crate-type=cdylib --compile -O -o "${LIB_PATH}" "${SCRIPT_DIR}/src/lib.rs"

echo "[verus] Running ${BIN_PATH} ${MODE} ${OUT_PY}..."
"${BIN_PATH}" "${MODE}" "${OUT_PY}"

echo "[verus] Running ${BIN_PATH} ${DISPATCH_MODE} ${DISPATCH_PY}..."
"${BIN_PATH}" "${DISPATCH_MODE}" "${DISPATCH_PY}"
