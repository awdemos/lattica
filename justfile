# Lattica task runner. CI and release packaging run via Dagger, never GitHub Actions.

default: test

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all -- --check

lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

test:
    cargo test --workspace

doc:
    cargo doc --workspace --no-deps

deny:
    cargo deny check licenses bans sources advisories

ci-local: fmt-check lint test doc deny

ci-dagger:
    dagger run python3 ci/dagger/ci.py

demo:
    cargo run -p lattica-cli --bin lattica -- demo --out demo-release --workers 3 --poison-one

package:
    ./scripts/package.sh --out dist
