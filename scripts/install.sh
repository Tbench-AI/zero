#!/usr/bin/env sh
# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
# One-command installer for standalone native Tbench Zero (`zeroc`, zero Python runtime).
set -eu

REPO="Tbench-AI/zero"
INSTALL_DIR="${ZERO_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${ZERO_VERSION:-latest}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS:$ARCH" in
  Linux:x86_64|Linux:amd64)
    ASSET="zeroc-linux-x86_64.tar.gz"
    DIR_NAME="zeroc-linux-x86_64"
    ;;
  Darwin:arm64|Darwin:aarch64)
    ASSET="zeroc-macos-arm64.tar.gz"
    DIR_NAME="zeroc-macos-arm64"
    ;;
  *)
    echo "Unsupported prebuilt platform: $OS/$ARCH. Build from source with:" >&2
    echo "  cc -std=c11 -O2 native/zeroc.c native/zero_lexer_parser.c native/zero_verify_native.c native/zero_codegen_native.c -o zeroc -ldl -lm" >&2
    exit 1
    ;;
esac

if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/$REPO/releases/latest/download"
else
  BASE_URL="https://github.com/$REPO/releases/download/$VERSION"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading $ASSET from $BASE_URL ..."
curl -fsSL "$BASE_URL/$ASSET" -o "$TMP_DIR/$ASSET"
curl -fsSL "$BASE_URL/SHA256SUMS.txt" -o "$TMP_DIR/SHA256SUMS.txt"

EXPECTED="$(grep "  $ASSET\$" "$TMP_DIR/SHA256SUMS.txt" | awk '{print $1}')"
if [ -z "$EXPECTED" ]; then
  echo "Checksum entry not found for $ASSET in SHA256SUMS.txt" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "$TMP_DIR/$ASSET" | awk '{print $1}')"
else
  ACTUAL="$(shasum -a 256 "$TMP_DIR/$ASSET" | awk '{print $1}')"
fi

if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "SHA-256 mismatch for $ASSET (expected $EXPECTED, got $ACTUAL)" >&2
  exit 1
fi

tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR"
mkdir -p "$INSTALL_DIR" "$HOME/.local/share/tbench-zero"
install -m 0755 "$TMP_DIR/$DIR_NAME/zeroc" "$INSTALL_DIR/zeroc"
cp -R "$TMP_DIR/$DIR_NAME/runtime" "$HOME/.local/share/tbench-zero/"

echo "Installed zeroc -> $INSTALL_DIR/zeroc (SHA-256 verified)"
"$INSTALL_DIR/zeroc" version || true
echo "Ensure $INSTALL_DIR is on your PATH, then run: zeroc check <kernel.zero> --target all"
