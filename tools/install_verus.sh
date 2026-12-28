#!/usr/bin/env bash
# Pinned, SHA-256-verified installer for the Verus verifier.
#
# Single source of truth for all CI workflows and local setups.
# Fails closed on unsupported OS/arch, missing SHA-256 tool, or digest mismatch
# BEFORE extracting the archive.
set -euo pipefail

VERUS_TAG="release/0.2026.12.13.c2ee748"
INSTALL_DIR="${VERUS_INSTALL_DIR-$HOME/.local/verus}"

# Guard VERUS_INSTALL_DIR before touching the filesystem
if [ -z "$INSTALL_DIR" ]; then
  echo "ERROR: VERUS_INSTALL_DIR must not be empty." >&2
  exit 1
fi
case "/$INSTALL_DIR/" in
  */../*)
    echo "ERROR: Refusing unsafe VERUS_INSTALL_DIR containing '..': ${INSTALL_DIR}" >&2
    exit 1
    ;;
esac
CLEAN_INSTALL_DIR="$(printf '%s' "$INSTALL_DIR" | sed 's:/*$::')"
CLEAN_HOME="$(printf '%s' "${HOME:-}" | sed 's:/*$::')"
if [ -z "$CLEAN_INSTALL_DIR" ] || [ "$CLEAN_INSTALL_DIR" = "/" ] || { [ -n "$CLEAN_HOME" ] && [ "$CLEAN_INSTALL_DIR" = "$CLEAN_HOME" ]; }; then
  echo "ERROR: Refusing unsafe VERUS_INSTALL_DIR: ${INSTALL_DIR}" >&2
  exit 1
fi

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}:${ARCH}" in
  Linux:x86_64)
    VERUS_PLATFORM="x86-linux"
    VERUS_ASSET="verus-0.2026.12.13.c2ee748-x86-linux.zip"
    EXPECTED_SHA256="89abcab3d7c28414c3f6b8a438e67a5d1f45d4432e67a6f565130be60d76e865"
    ;;
  Darwin:arm64)
    VERUS_PLATFORM="arm64-macos"
    VERUS_ASSET="verus-0.2026.12.13.c2ee748-arm64-macos.zip"
    EXPECTED_SHA256="cd4dadc450ecead8bc9b52a7e14f8da43d9d38d4fc57f157a23fc06a08afa6e3"
    ;;
  *)
    echo "ERROR: Unsupported platform for pinned Verus release (${OS}/${ARCH})." >&2
    exit 1
    ;;
esac

if command -v sha256sum >/dev/null 2>&1; then
  HASH_TOOL="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  HASH_TOOL="shasum"
else
  echo "ERROR: Neither sha256sum nor shasum is installed; refusing unverified Verus download." >&2
  exit 1
fi

VERUS_URL="https://github.com/verus-lang/verus/releases/download/${VERUS_TAG}/${VERUS_ASSET}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/verus_install.XXXXXX")"
TMP_ZIP="$TMP_DIR/verus.zip"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "Downloading pinned Verus release ${VERUS_TAG} (${VERUS_ASSET})..." >&2
curl -fsSL "$VERUS_URL" -o "$TMP_ZIP"

if [ "$HASH_TOOL" = "sha256sum" ]; then
  ACTUAL_SHA256="$(sha256sum "$TMP_ZIP" | awk '{print $1}')"
else
  ACTUAL_SHA256="$(shasum -a 256 "$TMP_ZIP" | awk '{print $1}')"
fi

if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
  echo "ERROR: SHA-256 verification failed for ${VERUS_ASSET}!" >&2
  echo "  expected: ${EXPECTED_SHA256}" >&2
  echo "  actual:   ${ACTUAL_SHA256}" >&2
  exit 1
fi

VERUS_SUBDIR="${CLEAN_INSTALL_DIR}/verus-${VERUS_PLATFORM}"
echo "SHA-256 verified (${ACTUAL_SHA256}). Extracting to ${CLEAN_INSTALL_DIR}..." >&2
mkdir -p "$CLEAN_INSTALL_DIR"
rm -rf "$VERUS_SUBDIR"
unzip -q -o "$TMP_ZIP" -d "$CLEAN_INSTALL_DIR"

VERUS_BIN="$(find "$VERUS_SUBDIR" -name verus -type f 2>/dev/null | head -n 1 || true)"
if [ -z "$VERUS_BIN" ] || [ ! -f "$VERUS_BIN" ]; then
  VERUS_BIN="$(find "$CLEAN_INSTALL_DIR" -name verus -type f | head -n 1)"
fi
if [ -z "$VERUS_BIN" ] || [ ! -f "$VERUS_BIN" ]; then
  echo "ERROR: Verus binary not found after extracting ${VERUS_ASSET} into ${CLEAN_INSTALL_DIR}." >&2
  exit 1
fi

chmod +x "$VERUS_BIN"
VERUS_DIR="$(dirname "$VERUS_BIN")"
export VERUS_BIN

if [ -n "${GITHUB_ENV:-}" ]; then
  echo "VERUS_BIN=${VERUS_BIN}" >> "$GITHUB_ENV"
fi
if [ -n "${GITHUB_PATH:-}" ]; then
  echo "${VERUS_DIR}" >> "$GITHUB_PATH"
fi

echo "Installed verified Verus binary at ${VERUS_BIN}" >&2
echo "${VERUS_BIN}"
