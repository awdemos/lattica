#!/usr/bin/env bash
# Build deterministic Lattica release artifacts: tarballs, and optionally
# .deb/.rpm packages via nfpm.
#
# Usage:
#   ./scripts/package.sh [--target <triple>]... [--out DIR] [--packages]
#
#   --target <triple>  Rust target triple; repeatable. Defaults to the
#                      host triple from `rustc -vV`.
#   --out DIR          Output directory (default: dist/).
#   --packages         Also build .deb and .rpm with nfpm into
#                      <out>/packages/. Requires nfpm on PATH.
#
# Environment:
#   FEATURES  Extra cargo features, e.g. FEATURES="--features cuda"
#             (default: empty; plain workspace defaults build pure-Rust
#             crypto with the auto CPU backend).
#   VERSION   Package version (default: from crates/lattica-cli/Cargo.toml
#             workspace version, or 0.1.0).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BIN_CRATES=(-p lattica-cli -p lattica-server -p lattica-worker)
BINARIES=(lattica lattica-server lattica-worker)

# Defaults
TARGETS=()
OUT_DIR="dist"
WITH_PACKAGES=0
FEATURES="${FEATURES:-}"

host_triple="$(rustc -vV | sed -n 's/^host: //p')"
if [[ -z "$host_triple" ]]; then
  echo "error: could not determine host triple from rustc -vV" >&2
  exit 1
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      [[ $# -ge 2 ]] || { echo "error: --target needs a value" >&2; exit 2; }
      TARGETS+=("$2")
      shift 2
      ;;
    --out)
      [[ $# -ge 2 ]] || { echo "error: --out needs a value" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --packages)
      WITH_PACKAGES=1
      shift
      ;;
    -h|--help)
      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=("$host_triple")
fi

VERSION="${VERSION:-$(grep -m1 '^version' Cargo.toml | sed -n 's/^version = "\(.*\)"$/\1/p')}"
if [[ -z "$VERSION" ]]; then
  VERSION="0.1.0"
fi

mkdir -p "$OUT_DIR"

# GNU tar gets deterministic flags; macOS/BSD tar falls back to plain mode.
if tar --version 2>/dev/null | grep -q GNU; then
  TAR_FLAGS=(--sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner)
else
  TAR_FLAGS=()
  echo "note: non-GNU tar detected, building non-deterministic archives" >&2
fi

# Map a rust triple to nfpm/deb and rpm arch values.
deb_arch() {
  case "$1" in
    x86_64*)  echo "amd64" ;;
    aarch64*) echo "arm64" ;;
    armv7*)   echo "armhf" ;;
    *)        echo "error: unmapped deb arch for $1" >&2; return 1 ;;
  esac
}
rpm_arch() {
  case "$1" in
    x86_64*)  echo "x86_64" ;;
    aarch64*) echo "aarch64" ;;
    armv7*)   echo "armv7hl" ;;
    *)        echo "error: unmapped rpm arch for $1" >&2; return 1 ;;
  esac
}

for triple in "${TARGETS[@]}"; do
  echo "==> building $triple"
  # shellcheck disable=SC2086
  cargo build --locked --release --target "$triple" "${BIN_CRATES[@]}" $FEATURES
  TARGET_ROOT="${CARGO_TARGET_DIR:-target}"

  archive="lattica-${VERSION}-${triple}"
  stage="$OUT_DIR/stage/$archive"
  rm -rf "$stage"
  mkdir -p "$stage/bin" "$stage/systemd"

  for bin in "${BINARIES[@]}"; do
    cp "$TARGET_ROOT/$triple/release/$bin" "$stage/bin/$bin"
  done
  cp LICENSE "$stage/"
  cp packaging/systemd/lattica-worker.service packaging/systemd/lattica-server.service "$stage/systemd/"

  tar "${TAR_FLAGS[@]}" -czf "$OUT_DIR/${archive}.tar.gz" -C "$OUT_DIR/stage" "$archive"
  echo "==> wrote $OUT_DIR/${archive}.tar.gz"

  if [[ "$WITH_PACKAGES" -eq 1 ]]; then
    if ! command -v nfpm >/dev/null 2>&1; then
      echo "error: --packages requested but nfpm is not on PATH." >&2
      echo "       install nfpm (https://github.com/goreleaser/nfpm) or run" >&2
      echo "       this script inside a container that provides it." >&2
      exit 1
    fi
    mkdir -p "$OUT_DIR/packages"

    render="$stage/nfpm.yaml"
    export VERSION
    export STAGE="$stage"
    # Render the template (envsubst keeps ${VAR} syntax intact).
    if command -v envsubst >/dev/null 2>&1; then
      envsubst '${VERSION} ${ARCH} ${STAGE}' \
        < packaging/nfpm/nfpm.yaml > "$render"
    else
      sed -e "s|\${VERSION}|${VERSION}|g" \
          -e "s|\${STAGE}|${STAGE}|g" \
          -e "s|\${ARCH}|$(deb_arch "$triple")|g" \
          packaging/nfpm/nfpm.yaml > "$render"
    fi

    # deb pass
    deb_cfg="$stage/nfpm-deb.yaml"
    sed "s|^arch: .*|arch: $(deb_arch "$triple")|" "$render" > "$deb_cfg"
    echo "==> nfpm deb ($triple)"
    NFPM_ARCH="$(deb_arch "$triple")" \
      nfpm package --config "$deb_cfg" --packager deb \
        --target "$OUT_DIR/packages/"

    # rpm pass
    rpm_cfg="$stage/nfpm-rpm.yaml"
    sed "s|^arch: .*|arch: $(rpm_arch "$triple")|" "$render" > "$rpm_cfg"
    echo "==> nfpm rpm ($triple)"
    NFPM_ARCH="$(rpm_arch "$triple")" \
      nfpm package --config "$rpm_cfg" --packager rpm \
        --target "$OUT_DIR/packages/"
  fi
done

echo "==> done: $OUT_DIR"