#!/usr/bin/env bash
# Build a deterministic Cargo source tarball for HEAD.
# Excludes OS package recipe directories (packaging/aur, packaging/homebrew) so
# release package checksums inside those recipes do not self-reference.
# Usage: ./scripts/package-source.sh [out.tar.gz]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VERSION="${VERSION:-$(grep -m1 '^version = ' Cargo.toml | sed -n 's/^version = "\(.*\)"$/\1/p')}"
VERSION="${VERSION:-0.1.0}"
OUT="${1:-dist/lattica-${VERSION}-source.tar.gz}"

mkdir -p "$(dirname "$OUT")"
git archive --format=tar --prefix="lattica-${VERSION}/" HEAD -- . ':!packaging/aur' ':!packaging/homebrew' | gzip -n -9 > "$OUT"
sha256sum "$OUT"
