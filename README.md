# Lattica

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

[![License: MITNCOAI-1.0](https://img.shields.io/badge/License-MITNCOAI--1.0-red.svg)](LICENSE)

**Post-quantum-secure distributed model quantization and verifiable weight releases.**

Lattica turns a multi-hundred-GB model checkpoint into small, independently verifiable work units. Heterogeneous workers on macOS (Metal / unified memory), Linux x86_64 and aarch64 (CUDA, DGX Spark, or CPU), musl static builds, and Arch Linux poll a coordinator for leases, run QTIP-style trellis quantization locally, and sign their outputs. The coordinator verifies every piece and assembles deterministic shards with post-quantum release signatures and an offline SLH-DSA root certificate.

The name **Lattica** joins the two mathematics underneath it: **lattice-based post-quantum cryptography** (ML-KEM, ML-DSA, SLH-DSA) and **trellis/lattice code quantization** for weights. One lattice protects the pipeline; the other compresses the model.

> Scope: Lattica is a post-quantum weight pipeline for ML training outputs and checkpoint preparation. Inference serving and inventing a brand-new quantizer family are non-goals. The encoder is a deterministic QTIP-style Viterbi trellis quantizer in the family of ExLlamaV3's converter, plus LDLQ-style feedback and Hessian-weighted error metrics.

---

## Why Lattica

- **Verifiable untrusted compute.** A single bad piece can silently corrupt a model. Nothing is trusted on its own: pieces carry ML-DSA-65 worker signatures, SHA-256 / BLAKE3 digests, structural checks, canary known-answer checks, Hessian proxy error checks, cross-worker quorum corroboration, and reputation tiers.
- **Post-quantum by default.** TLS 1.3 restricted to hybrid **X25519MLKEM768** via `rustls` + `aws-lc-rs`. Workers perform a real pre-handshake and refuse non-hybrid sessions. Piece, lease, and release signatures use FIPS 204 **ML-DSA**; root certification uses FIPS 205 **SLH-DSA**; optional private payload wrapping uses FIPS 203 **ML-KEM-768**.
- **One set of encodes, many memory budgets.** A manifest maps every tensor region to all verified bit-width variants (for example 1.5, 2, 3, and 4 bits per weight). Loaders call `manifest.select(budget_bpw)` to pick the best variant per group within a hardware budget.
- **MoE-aware planning.** Gate and up projections split by expert half; down projections stay whole per expert at one width, because error feedback runs along the input dimension.
- **Stateless coordinator.** Coordinator state lives in SQL (`sqlx` + SQLite) and a content-addressed object store with HMAC-signed URLs. Restarting the coordinator preserves jobs, leases, keys, and published releases.

## Architecture

```text
        HF / S3 / R2 / MinIO  (BF16 slices via signed URLs, Hessian Cholesky cached)
                     |
                     v
   +---------------------------------------------------------------+
   |  lattica-server (coordinator)                                 |
   |  planner import -> SQLite unit DB -> lease scheduler          |
   |  -> structural / crypto / statistical / quorum verifier       |
   |  -> reputation & revocation -> shard assembler -> release key |
   +-----------------------+---------------------------------------+
                           |  HTTPS JSON + binary pieces
            TLS 1.3, X25519MLKEM768 only, ML-DSA-65 signed leases
                           |
        +------------------+------------------+------------------+
        |                  |                  |                  |
   +---------+       +---------+       +-------------+     +------------+
   | macOS   |       | Linux   |       | DGX Spark / |     | Arch / musl|
   | Metal   |       | CUDA    |       | aarch64     |     | CPU/static |
   +---------+       +---------+       +-------------+     +------------+
```

Workers open only outbound HTTPS connections. No worker ports need to be reachable from the coordinator.

## Workspace

| Crate | Responsibility |
|---|---|
| `crates/lattica-core` | Piece and manifest formats, `Job` / `Unit` / `Piece` types, BF16 `Tensor` helpers, MoE unit planner, SHA-256 / SHA3-256 / BLAKE3 digests, BLAKE3 Merkle trees, deterministic unit IDs. No I/O. |
| `crates/lattica-crypto` | ML-DSA-65, ML-DSA-87, SLH-DSA (`Shake128f`), ML-KEM-768 wrapping XChaCha20-Poly1305 or AES-256-GCM keys, Ed25519 + ML-DSA-65 composite signatures, algorithm allowlists, strict hybrid `X25519MLKEM768` TLS configs. |
| `crates/lattica-proto` | OpenAPI **3.1.0** document (`utoipa`), request/response DTOs, canonical signing bytes, and a typed `reqwest` client. |
| `crates/lattica-compute` | `Backend` trait, canonical CPU backend, feature-gated `cuda` (`cudarc`) and `metal` backends with runtime probing, and a portable fallback backend. |
| `crates/lattica-quant` | Fixed-order f64 Hessian accumulation, Cholesky and LDL factorization with ridge, Viterbi trellis encoder with 1-tap LDLQ feedback, exact reference decoder, proxy error, and KL / perplexity / top-1 audit metrics. |
| `crates/lattica-server` | `axum` + `sqlx` coordinator, challenge registration, signed leases, heartbeats, lease close, revocation list, content-addressed blob store with HMAC-signed URLs, verification, quorum adjudication, shard assembler, release signing, Prometheus `/metrics`, HTML `/dashboard`. |
| `crates/lattica-worker` | Outbound-only `tokio` / `reqwest` worker daemon, 0600 ML-DSA key files, hybrid TLS preflight enforcement, revocations, heartbeats, piece signing, per-batch Merkle roots, adaptive batch sizing. |
| `crates/lattica-cli` | `lattica` CLI: `serve`, `worker`, `plan`, `submit`, `calibrate`, `quantize`, `publish`, `verify`, and `demo`. |

### Backend trait

```rust
pub trait Backend: Send + Sync {
    fn caps(&self) -> Caps;
    fn hessian_accum(&self, x: &Tensor, h: &mut Tensor) -> Result<()>;
    fn trellis_encode(&self, w: &Tensor, h_chol: &Tensor, bpw: Bpw) -> Result<Piece>;
    fn decode_ref(&self, p: &Piece) -> Result<Tensor>;
}
```

## Cryptography

| Function | Algorithm | Rust implementation |
|---|---|---|
| Transport | TLS 1.3 with hybrid **X25519MLKEM768** only | `rustls` 0.23 `aws_lc_rs` provider |
| Worker identity, challenge, lease and piece signatures | **ML-DSA-65** (FIPS 204) | RustCrypto `ml-dsa` |
| Release signing | **ML-DSA-87** (FIPS 204) | RustCrypto `ml-dsa` |
| Offline root certification of release key | **SLH-DSA SHAKE-128f** (FIPS 205) | RustCrypto `slh-dsa` |
| Optional private payload wrapping | **ML-KEM-768** (FIPS 203) + **XChaCha20-Poly1305** or **AES-256-GCM** | `ml-kem`, `chacha20poly1305`, `aes-gcm` |
| Integrity | **SHA-256**, **SHA3-256**, **BLAKE3** Merkle trees, `xxh64` for non-security error detection only | `sha2`, `sha3`, `blake3`, `xxhash-rust` |

Additional properties:

- Canonical piece and signing messages use deterministic `postcard` encoding, and ML-DSA signing is deterministic.
- Every key and signature carries an `AlgorithmId`. `KeyAllowlist` supports retiring an algorithm by configuration; `verify_with_allowlist` checks policy before cryptographic verification.
- `CompositeEd25519MlDsa65` supports composite rollout (`ed_sig || ml_dsa_sig`, verifying both halves).
- Server keys persist in `<store_dir>/keys.json` with mode `0600` so restarts keep identity. Production deployments should load release/root secrets from an HSM or KMS (or pass root and release secrets via `ServerConfig` from an offline ceremony). The root private key is never published; releases embed the root public key and certificate so verifiers can pin `root-public-key.hex`.

## Verification and release provenance

1. **Structural.** Header version, unit ID, tensor shape, bit width, code range, non-negative positive scales, SHA-256, and BLAKE3 digests.
2. **Redundancy and canaries.** A configurable percentage of units plus canaries receive replication targets across distinct workers. Canary units with sealed known-answer digests (`codes_sha256_hex`) reject mismatches immediately. Sealed digests and proxy baselines are computed from the BF16-decoded weight bytes workers actually receive, using a width-aware uniform baseline.
3. **Statistical.** Every uploaded piece is decoded, and Hessian-weighted proxy error `(w - wq)^T H (w - wq) / (w^T H w + eps)` is checked for peer outliers relative to peer pieces and the width baseline (with a sanity floor and 5-minute rejection cooldown so deterministic jobs cannot deadlock). The server evaluates the quadratic form directly from the Cholesky factor via `||L^T e||^2` in O(cols^2) rather than reconstructing H in O(cols^3). Within-tolerance differing candidates are held as corroborating clusters rather than blindly penalizing honest workers; quorum requires agreement from `target` distinct workers on identical codes, and that cluster becomes canonical.
4. **Reputation tiers.** Workers start in `"new"` tier (replicated verification) and graduate to `"trusted"` (`reputation >= 10`). Server-tracked mismatches increment on objective failures (signature/digest, canary, proxy outlier).
5. **Release audit.** Assembly re-hashes all shards, builds a BLAKE3 Merkle root over shard hashes, computes surrogate logit audit metrics (`mean_kl`, `p99_kl`, perplexities, `top1_agreement`) between original and quantized weights on a deterministic projection, signs `ReleaseAttestation` with ML-DSA-87, and certifies the release key with the SLH-DSA root key.

`lattica verify` independently checks every shard hash and length, the Merkle root, `manifest.json` and `receipts.json` byte digests, root key ID and SLH-DSA certificate, ML-DSA-87 release signature (which covers `receipts_sha256`), shard record offsets, and every canonical model record's matching worker signature in `receipts.json` against `workers.json`.

Shard container format: ASCII magic `LATSHRD1`, followed by records of `[u64 LE frame_length][postcard ShardRecord bytes]`. Shard records hold **unsigned deterministic model data only** (unit ID, shape, width, codebook/chunk IDs, codes, scales, index), so shard files and the manifest BLAKE3 Merkle root are **byte-identical across independent runs and worker key sets**. Worker signatures and key IDs live in `receipts.json` as `PieceReceipt` entries, one per manifest variant, bound by `receipts_sha256` inside the ML-DSA-87 signed release attestation. `ManifestVariant.byte_offset` points to the frame length prefix and `byte_length` is the full frame length (including the 8-byte prefix). `Manifest::select(budget_bpw)` picks the largest variant within budget per group and explicitly reports any single-width fallback groups in `SelectedManifest::over_budget_units`.

## Install

Prebuilt signed release artifacts (including `SHA256SUMS` and MITNCOAI-1.0 `LICENSE`) are published on the [GitHub Releases page](https://github.com/awdemos/lattica/releases):

```bash
curl -LO https://github.com/awdemos/lattica/releases/download/v0.1.0/lattica-0.1.0-x86_64-unknown-linux-gnu.tar.gz
curl -LO https://github.com/awdemos/lattica/releases/download/v0.1.0/SHA256SUMS
sha256sum -c SHA256SUMS
tar -xzf lattica-0.1.0-x86_64-unknown-linux-gnu.tar.gz
sudo install -Dm755 lattica-0.1.0-x86_64-unknown-linux-gnu/bin/{lattica,lattica-server,lattica-worker} /usr/local/bin/
```

- Arch Linux: `packaging/aur/lattica-bin` (pinned binary release checksums) or `packaging/aur/lattica-git` (builds from source).
- Homebrew: `packaging/homebrew/lattica.rb` (source build from the release source archive).
- `.deb` / `.rpm`: `./scripts/package.sh --target x86_64-unknown-linux-gnu --out dist --packages` (requires `nfpm`).

## Quickstart

Requirements: Rust 1.88+ (edition 2024), Cargo, and a C compiler for `aws-lc-sys` and bundled SQLite. The default build needs **no CUDA toolkit**.

### One-command local demo (with a poisoned worker)

```bash
cargo build --release -p lattica-cli -p lattica-server -p lattica-worker

# 3 honest workers plus 1 fault-injecting worker; produces and verifies a signed release
./target/release/lattica demo --out demo-release --workers 3 --poison-one

# Re-verify offline (uses root-public-key.hex written by the pipeline)
./target/release/lattica verify --release demo-release --full
```

`quantize` runs the same real coordinator and worker crates locally without the poison node and writes `root-public-key.hex` alongside `manifest.json`, `receipts.json`, `attestation.json`, `release.json`, `workers.json`, and `shards/`.

### Separate processes (server, plan/submit, workers, publish)

Terminal 1, coordinator (no `--public-url` needed; signed URLs derive from the request `Host` header):

```bash
./target/release/lattica-server \
  --bind 127.0.0.1:8484 \
  --database-url sqlite:lattica.db \
  --store-dir ./lattica-data
```

Terminal 2, plan a multi-width MoE + dense fixture and submit it once workers or the server are ready (workers started before a job exists simply poll; they do not exit):

```bash
./target/release/lattica plan --out ./job-plan --widths 1.5,2,4
./target/release/lattica submit --plan ./job-plan --coordinator http://127.0.0.1:8484 --wait
```

Terminals 3-5, workers (plain HTTP is only allowed with `--allow-insecure-loopback` on loopback hosts for local development):

```bash
./target/release/lattica-worker \
  --coordinator http://127.0.0.1:8484 \
  --key-file ./worker-1-key.json \
  --label metal-studio \
  --backend auto \
  --max-batch 4 \
  --allow-insecure-loopback
```

Publish and verify a root-pinned release from the running coordinator:

```bash
./target/release/lattica publish \
  --coordinator http://127.0.0.1:8484 \
  --job-id <JOB_ID> \
  --out ./published-release

./target/release/lattica verify --release ./published-release --budget 2.0
```

For production TLS, omit `--allow-insecure-loopback`. Workers then require an `https://` coordinator and verify that the session negotiated `X25519MLKEM768` before sending traffic. `--allow-non-hybrid-tls` is a debug-only override. Plain HTTP to non-loopback hosts is refused unconditionally.

## HTTP protocol

All request and response bodies are JSON except binary piece and blob uploads/downloads.

| Method and path | Purpose |
|---|---|
| `POST /api/workers` | Register ML-DSA public key and capabilities; returns challenge |
| `POST /api/workers/verify` | Submit challenge signature; returns session token and reputation tier |
| `POST /api/jobs` | Create a planned job with units and blob digests (requires worker session or operator token; validates input_dim and exact blob byte lengths) |
| `GET /api/jobs` and `GET /api/jobs/{id}` | Job progress, leaderboard, manifest, and release info |
| `POST /api/jobs/{id}/publish` | Assemble, sign, audit, and return the release (requires worker session or operator token; idempotent) |
| `POST /api/leases` | Lease units sized to worker capabilities; returns signed lease and signed blob URLs |
| `POST /api/leases/{id}/heartbeat` | Extend active lease and receive revoked key IDs |
| `POST /api/leases/{id}/close` | Close batch lease and immediately release unaccepted units |
| `PUT /api/pieces/{unit}` | Binary `Piece` upload with bearer session and `x-lattica-lease-id` headers |
| `PUT` / `GET /api/blobs/{key}` | Content-addressed blob upload and signed URL download (`GET` supports HTTP `Range: bytes=start-end` with `206 Partial Content`) |
| `GET /api/revocations` and `POST /api/revocations` | Signed ML-DSA revocation list (GET public, POST requires operator bearer token) |
| `GET /api/jobs/{id}/receipts.json` | Raw signed piece receipts file for published release |
| `GET /api/server-key` | Coordinator lease/release/root public keys and key IDs |
| `GET /api/openapi.json` | OpenAPI 3.1.0 document |
| `GET /metrics` | Prometheus metrics |
| `GET /` and `GET /dashboard` | Self-contained HTML progress dashboard |

## Platform matrix and features

| Target | Cargo features | Backend behavior |
|---|---|---|
| `aarch64-apple-darwin` | `metal` (`--features lattica-compute/metal`) | Probes `metal::Device::system_default()`, reports Metal caps, runs canonical trellis path. CPU and portable fallback always available. |
| `x86_64-unknown-linux-gnu` | `cuda` (`--features lattica-compute/cuda`) | Uses `cudarc` with dynamic loading to probe a CUDA driver context without requiring `libcuda.so` at link time; falls back cleanly when CUDA absent. |
| `aarch64-unknown-linux-gnu` (DGX Spark class) | `cuda` or default CPU | Canonical trellis path. |
| `x86_64-unknown-linux-musl` | default CPU | Pure-Rust RustCrypto signatures/KEM/AEAD; static musl tarball via `cargo-zigbuild` or `cross`. Note TLS 1.3 transport uses `aws-lc-rs` in `rustls`. |
| Arch Linux (`gnu`) | `lattica-bin` / `lattica-git` | AUR `PKGBUILD`s and systemd user units included. |

The trellis Viterbi dynamic program is sequential along columns by nature; CUDA and Metal backends currently provide driver/device probing and canonical output paths, with the deterministic CPU reference execution guaranteeing identical integer codes across backends. GPU-resident kernel dispatch is a drop-in extension behind `Backend`.

### Packaging

- Cross builds: `Cross.toml` and `cargo-zigbuild` are supported.
- Tarballs (and `.deb` / `.rpm` when `nfpm` is available):
  ```bash
  ./scripts/package.sh --target x86_64-unknown-linux-gnu --out dist
  ./scripts/package.sh --target x86_64-unknown-linux-musl --out dist --packages
  ```
- Arch: `packaging/aur/lattica-bin/PKGBUILD` and `packaging/aur/lattica-git/PKGBUILD`. Replace `SKIP` checksums with release checksums when publishing a tag.
- systemd user units: `packaging/systemd/lattica-server.service` and `packaging/systemd/lattica-worker.service` (`systemctl --user enable --now lattica-server`). Use `systemctl --user edit lattica-worker` to set your coordinator URL before starting.
- macOS LaunchAgent: `packaging/launchd/com.lattica.worker.plist`.
- Homebrew formula: `packaging/homebrew/lattica.rb` (update `sha256` on release).

## CI and supply chain

CI and release builds use **Dagger** with the local Dagger engine. There are intentionally no GitHub Actions workflows in this repository.

```bash
dagger run python3 ci/dagger/ci.py
```

`ci/dagger/ci.py` uses only Python stdlib. It loads `rust:1.100-bookworm` offline from a cached OCI archive (created on first run from a local `docker save` image plus `skopeo copy` into OCI layout), mounts the host Cargo registry cache read-only for offline builds and uses a persistent Dagger cache volume for `target/`, and runs `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test --workspace`, `cargo doc`, release binary builds, and `scripts/package.sh`, exporting artifacts to `dist/dagger-artifacts/` (pass `--skip-package` to run tests/lints/builds without packaging or export).

`cargo-deny` is configured in `deny.toml` and passes `licenses`, `bans`, `sources`, and `advisories` checks:

```bash
cargo deny check licenses bans sources advisories
```

## Operational security notes

- Workers execute only the compiled shipped encoder, never job-supplied code.
- Worker private keys are written atomically to `0600` JSON key files and redacted from `Debug` output. Identities older than 90 days rotate automatically on worker startup (`WorkerIdentity::rotate_at` also rotates on demand). Workers pause briefly before leasing if Linux thermal zones exceed `thermal_limit_celsius` (default 90 C).
- Server keys persist on disk for stateless restarts; for production fleets mount release/root keys from an HSM/KMS or offline signing service. Keep the SLH-DSA root private key offline between release ceremonies.
- **Operator credential and admin routes.** The coordinator loads or creates an operator token at `<store_dir>/operator-token` (mode `0600`; configurable via `ServerConfig::operator_token`). `POST /api/revocations` requires `Authorization: Bearer <operator-token>` (missing token gets 401, worker session gets 403). Revoked worker keys are blocked server-side on session authentication, re-registration, and challenge verification, and revocation list caches are invalidated immediately. `POST /api/jobs` and `POST /api/jobs/{id}/publish` require a valid worker session or operator token (anonymous calls get 401). Worker sessions expire after `session_ttl_secs` (default 24 h), and lease/piece endpoints apply per-worker rate limits (`rate_limit_per_minute`, default 10,000/min, 429 on excess). Rejected piece payloads are never written to disk and at most 2 recent rejections per `(unit, worker)` per 5 minutes are accepted before returning HTTP 429.
- Hybrid key shares are 1,216 bytes (vs 32 for X25519); older reverse proxies or CDNs may drop large ClientHello packets. Test the full proxy path before putting Lattica behind a CDN, or connect workers directly to the coordinator ingress.
- Shards contain canonical unsigned model records (`ShardRecord`), so identical jobs and quantizer inputs produce byte-identical shard files and identical manifest Merkle roots across runs, independent of which worker keys encoded or signed the pieces. Worker provenance stays signed in `receipts.json`, verified offline by `lattica verify`. Encoder rounding and f64 accumulation order are fixed.

## Current implementation boundaries

Lattica is a working end-to-end pipeline and test suite, with these deliberate boundaries at v0.1:

- **SQL backend.** The coordinator uses `sqlx` with SQLite (WAL journal, 30 s busy timeout, single connection for `:memory:`). The Postgres driver is enabled in `sqlx` dependencies for a future pool abstraction, but schema DDL is currently SQLite dialect.
- **Object store.** Workers fetch weights and Cholesky blobs over HTTP with HMAC-signed expiring URLs from a content-addressed store on disk. Mirroring an S3/R2/MinIO bucket into that store works out of the box; native S3 SigV4 presigning against an external bucket is an adapter hook rather than a built-in SDK client.
- **GPU backends.** `cuda` (`cudarc`) and `metal` features perform real runtime driver/device probing and report device capabilities. Trellis encoding itself runs through the canonical deterministic reference loop so CPU, CUDA, and Metal workers produce identical integer codes; native GPU Viterbi/hessian kernels are not yet dispatched.
- **Release audit.** Offline release audit computes KL, perplexity, and top-1 agreement on a deterministic surrogate linear projection of layer weights rather than a full forward pass of a trillion-parameter model. Piece-level proxy error uses the actual layer Hessian.

## License

**MIT + NO CLAUDE + NO OPENAI License (`MITNCOAI-1.0`)**, SPDX identifier `LicenseRef-MITNCOAI-1.0`. Full text in [`LICENSE`](LICENSE).

`MITNCOAI-1.0` grants MIT-style permissions (use, copy, modify, merge, publish, distribute, sublicense, and sell) to everyone **except** Anthropic, PBC and OpenAI, LP (their affiliates, personnel acting on their behalf, crawlers, training/evaluation pipelines, products, and internal research models), with an express text-and-data-mining opt-out under EU DSM Directive Art. 4(3) and equivalent laws. Redistribution and derivative works (including derived model weights and datasets) must carry the notice and flow down Section 2.

When quantizing and redistributing derived model weights, also verify the upstream checkpoint's license and terms.

## Parallelism and throughput notes

- Workers process units within a lease concurrently up to `unit_concurrency` (`--unit-concurrency` on `lattica-worker` and `lattica worker`; `0` means auto, clamped to 2..=16 CPU cores; `1` forces sequential). Results are folded back in original lease order so batch Merkle roots and piece outputs are bit-identical to sequential execution.
- The 1.5 bpw trellis rung uses a 3-level uniform scalar alphabet (`log2(3) ≈ 1.585` scalar bits), distinct from 2.0 bpw's 4-level alphabet, so the 1.5-bit budget rung is never silently identical to 2.0 bpw.

## Benchmarking

Run the end-to-end release benchmark against an in-process coordinator and real workers (validates every variant hash against a local BF16 CPU reference):

```bash
cargo run --release --example bench -p lattica-cli -- --size 384 --projections 8 --workers 4
```

Flags: `--size` (square tensor dimension), `--projections` (tensor count), `--workers` (worker tasks), `--widths` (comma-separated ladder, default `1.5,2,3,4`), `--unit-concurrency` (per-worker parallel units per lease, `0` auto or `1` sequential). Output JSON reports worker wall time, publish/verify times, units/s, encoded weights/s, and Merkle root.
