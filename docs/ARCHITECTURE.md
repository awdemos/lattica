# Lattica architecture and formats

Lattica is a post-quantum-secure distributed model quantization pipeline for ML checkpoints. A coordinator plans and schedules work, verifies signed results from heterogeneous workers, and assembles reproducible shards with a post-quantum release attestation.

## System topology

```text
            HF / S3 / object storage (pinned revision)
                              |
                              v
     +-------------------------------------------------------+
     | lattica-server (coordinator)                          |
     | jobs/units (SQL) -> lease scheduler -> verifier       |
     | -> reputation & revocations -> shard assembler        |
     | -> ML-DSA-87 release key + SLH-DSA root certificate   |
     +-----------------------+-------------------------------+
                             | HTTPS JSON + binary pieces
               TLS 1.3 restricted to X25519MLKEM768
                             |
          +------------------+------------------+------------------+
          |                  |                  |                  |
    +-----------+      +-----------+     +--------------+    +-----------+
    | macOS     |      | Linux     |     | aarch64      |    | Arch/musl |
    | Metal     |      | CUDA      |     | (Spark class)|    | CPU       |
    +-----------+      +-----------+     +--------------+    +-----------+
```

Workers make only outbound HTTPS requests and poll for leases, so they run behind NAT with no open ports. Coordinator state is held in SQL and a content-addressed object store so a coordinator process can restart at any time without losing jobs or signing identity.

## Crates and responsibilities

- **`lattica-core`**: pure data formats with no I/O: `Tensor` (BF16 conversion), `Unit` and `SliceRange`, MoE planner, `Bpw`, `Piece` and `PieceHeader`, `ShardRecord` and `PieceReceipt`, shard frame codec, `Manifest` and `SelectedManifest`, job and algorithm identifiers, SHA-256 / SHA3-256 / BLAKE3 digests, and BLAKE3 Merkle trees.
- **`lattica-crypto`**: FIPS 204 ML-DSA-65 and ML-DSA-87, FIPS 205 SLH-DSA (`Shake128f`), FIPS 203 ML-KEM-768 wrapping XChaCha20-Poly1305 or AES-256-GCM keys, Ed25519 + ML-DSA-65 composite signatures, `KeyAllowlist`, HMAC-SHA256, and `rustls` (`aws_lc_rs`) TLS 1.3 configurations pinned to `X25519MLKEM768`.
- **`lattica-proto`**: OpenAPI 3.1 document (`utoipa`), HTTP request/response DTOs, canonical signing-byte helpers, and a typed `reqwest` client. Bearer tokens are only attached to same-origin URLs, and binary blob helpers include HTTP `Range` support (`download_blob_range`).
- **`lattica-compute`**: `Backend` trait with `CpuBackend`, feature-gated `CudaBackend` (`cudarc`) and `MetalBackend` (`metal` on macOS) with runtime device probing, and a portable fallback backend.
- **`lattica-quant`**: fixed-order f64 Hessian accumulation, Cholesky and LDL factorization with ridge regularization, Viterbi trellis encoder with 1-tap LDLQ feedback, exact reference decoder, Hessian proxy error (`proxy_error` and O(n^2) Cholesky-direct `proxy_error_cholesky`), and KL / perplexity / top-1 metrics.
- **`lattica-server`**: `axum` + `sqlx` coordinator with SQLite WAL persistence, worker challenge sessions, ML-DSA-signed leases and revocations, operator-gated administration, rate limits, peer-median and canary verification, quorum adjudication, reputation tiers, shard assembly, release signing, Prometheus metrics, and HTML dashboard.
- **`lattica-worker`**: `tokio` / `reqwest` outbound daemon with `0600` ML-DSA-65 key files, 90-day key rotation, hybrid-PQ TLS preflight enforcement and redirect downgrade protection, concurrent bounded unit execution per lease, heartbeats, and deterministic batch Merkle roots.
- **`lattica-cli`**: `lattica` binary with `serve`, `worker`, `plan`, `submit`, `calibrate`, `quantize`, `publish`, `verify`, and `demo`, plus offline release verification and a release throughput benchmark example.

## Unit planning and blobs

- Gate and up projections split into two row halves per expert and emit units for each width in the ladder. Down projections stay whole at a single (maximum) width per expert, because feedback runs along the input dimension. Other dense tensors stay whole per width.
- `UnitId` is a deterministic BLAKE3-derived identifier of `(layer, tensor_name, slice, cols, width, projection, expert, calibration_hash, seed)`, so identical job specifications yield identical unit IDs across runs.
- Weights blobs are raw BF16 little-endian bytes of the exact unit slice (`[rows.len(), cols]`). Hessian blobs are the lower-triangular Cholesky factor `L` (`L L^T = H + ridge I`) as raw f32 little-endian bytes of shape `[input_dim, input_dim]`. Hessians and Cholesky factors are computed once during planning/calibration and cached in the object store.

## Canonical piece encoding and sealed answers

- Weights are decoded from the uploaded BF16 blob before encoding. Sealed canary answers (`codes_sha256_hex` over little-endian u32 codes) and uniform proxy baselines are also computed from the BF16-decoded weights using the target width's alphabet size.
- The trellis alphabet has `max(2, min(64, round(2^bpw)))` symmetric unit-spaced levels: 1.5 bpw uses 3 levels (`log2(3) ≈ 1.585` bits), 2.0 bpw uses 4 levels, and so on. Per-chunk scales map levels onto the weight chunk magnitude with a positive floor.
- Viterbi encoding runs columns left to right in fixed order, scoring `(diag * e_c + subdiag * e_{c-1})^2 + penalty(state, symbol)` in f64 with ascending-state tie resolution. `Piece::payload_bytes` serializes only `(codes, scales, index)` with canonical `postcard`, so `header.blake3` and `header.sha256` are model-only digests independent of the signer.
- `Piece::signing_bytes()` serializes header plus payload (excluding the `signature` field) with `postcard` fixed-order struct encoding; ML-DSA signatures are deterministic.

## Lease lifecycle and verification pipeline

1. **Registration:** a worker submits its public key and algorithm to `POST /api/workers`, receives a 300-second challenge, signs it with ML-DSA-65 (or an allowlisted signature algorithm), and exchanges it at `POST /api/workers/verify` for a session token. Revoked keys are refused at registration and challenge verification. Challenge consumption is atomic and only happens after signature verification.
2. **Leases:** `POST /api/leases` returns an ML-DSA-65 signed `SignedLease` plus signed expiring blob URLs. An empty work queue returns a signed empty lease (`units: []`) with HTTP 200 rather than an error so workers can poll across job boundaries. Workers can close finished batches early with `POST /api/leases/{id}/close`, immediately releasing unaccepted assignments.
3. **Upload checks:** `PUT /api/pieces/{unit}` requires a valid bearer session and active unexpired lease covering that unit. Piece `header.key_id` and `header.sig_alg` must match the session identity. Rejected payloads are never written to disk; a unit-worker pair with 2 recent rejections in 5 minutes receives HTTP 429 until cooldown. A partial unique index enforces at most one accepted piece per `(unit_id, worker_id)`.
4. **Verification layers:**
   - Structural: format version, unit ID, shape, width, code range, finite positive scales, and SHA-256 / BLAKE3 digests.
   - Canary known-answer: canary codes must match the sealed SHA-256 of their codes.
   - Signature: verified under `KeyAllowlist` with ML-DSA-65 (or the registered algorithm).
   - Statistical: proxy error computed directly from Cholesky via `||L^T e||^2` in O(cols^2) and compared as a peer-outlier check against peer median error with a width-baseline floor.
   - Reputation and quorum: untrusted `"new"` workers require distinct-worker corroboration (at least two workers with matching codes) before a unit verifies; trusted workers earn single-piece verification on target-1 units. The agreeing cluster becomes canonical, and exactly one piece row per unit is marked `canonical = 1`.

## Reproducible shards and provenance receipts

Shard files (`shards/shard-00000.lat`, etc.) use:

- 8-byte ASCII magic `LATSHRD1`
- Repeated framed records: `[u64 LE frame_length][postcard ShardRecord bytes]`, where `frame_length` is the total frame byte length including the 8-byte prefix. `ManifestVariant.byte_offset` is the offset of the length prefix and `byte_length` equals `frame_length`.

`ShardRecord` contains only model data (unit ID, shape, width, codebook ID, chunk length, codes, scales, index), never worker key IDs or signatures. Combined with deterministic unit IDs and a fixed packing order, shard bytes and `manifest.merkle_root` (BLAKE3 Merkle root over sorted shard BLAKE3 hashes) are byte-identical across independent runs, worker key sets, worker counts, and scheduling orders.

Worker provenance lives in `receipts.json` (`Vec<PieceReceipt>` with one receipt per manifest variant). `ReleaseAttestation.receipts_sha256` is the SHA-256 of the exact `receipts.json` bytes and is included in `attestation_message` signed by the ML-DSA-87 release key. An SLH-DSA root key signs `certificate_message` over the release key, key ID, and manifest Merkle root. Release directories also include `workers.json` (public keys for receipts) and `root-public-key.hex` for pinning.

## Release directory layout

```text
release/
  manifest.json
  attestation.json
  release.json
  receipts.json
  workers.json
  root-public-key.hex
  shards/
    shard-00000.lat
    ...
```

## Multi-budget selection

`Manifest::select(budget_bpw)` picks the largest encoded variant at or below budget for each group and records any group whose smallest variant still exceeds budget (for example a down projection encoded at one width) in `SelectedManifest::over_budget_units` so budget overruns are explicit rather than silent.
