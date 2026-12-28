#!/usr/bin/env python3
"""Dagger CI pipeline for Lattica (no GitHub Actions).

Usage:
    dagger run python3 ci/dagger/ci.py [--skip-package]

Uses only Python stdlib and runs inside the local Dagger engine. The Rust build
image is imported offline from a cached OCI archive exported from the local
Docker/Podman image store via `docker save` and `skopeo copy`.
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[2]
IMAGE_REF = os.environ.get("LATTICA_CI_IMAGE", "rust:1.100-bookworm")
DEFAULT_CACHE = pathlib.Path.home() / ".cache" / "lattica-dagger"
OCI_ARCHIVE = pathlib.Path(os.environ.get("LATTICA_CI_OCI", DEFAULT_CACHE / "rust-bookworm-oci.tar"))


def ensure_oci_archive() -> None:
    if OCI_ARCHIVE.is_file():
        return
    if shutil.which("docker") is None or shutil.which("skopeo") is None:
        raise SystemExit(
            f"cached OCI image missing at {OCI_ARCHIVE} and docker/skopeo not on PATH"
        )
    OCI_ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    docker_tar = OCI_ARCHIVE.with_suffix(".docker.tar")
    subprocess.run(["docker", "save", IMAGE_REF, "-o", str(docker_tar)], check=True)
    try:
        subprocess.run(
            [
                "skopeo",
                "copy",
                f"docker-archive:{docker_tar}",
                f"oci-archive:{OCI_ARCHIVE}:{IMAGE_REF}",
            ],
            check=True,
        )
    finally:
        docker_tar.unlink(missing_ok=True)


class DaggerSession:
    def __init__(self) -> None:
        port = os.environ.get("DAGGER_SESSION_PORT")
        token = os.environ.get("DAGGER_SESSION_TOKEN")
        if not port or not token:
            raise SystemExit("run this script via: dagger run python3 ci/dagger/ci.py")
        self.url = f"http://127.0.0.1:{port}/query"
        self.auth = "Basic " + base64.b64encode(f"{token}:".encode()).decode()

    def query(self, query: str, variables: dict[str, object], timeout: int = 1800) -> dict:
        body = json.dumps({"query": query, "variables": variables}).encode()
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"content-type": "application/json", "authorization": self.auth},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as err:
            raise RuntimeError(f"Dagger HTTP {err.code}: {err.read().decode()}") from err
        if payload.get("errors"):
            raise RuntimeError(f"Dagger GraphQL error: {payload['errors']}")
        return payload["data"]


def wrap_container_steps(steps: list[list[str]], leaf: str) -> str:
    chain = leaf
    for cmd in reversed(steps):
        chain = f"withExec(args: {json.dumps(cmd)}, expect: ANY) {{ {chain} }}"
    return chain


def find_combined_output(obj: object) -> str:
    if isinstance(obj, dict):
        if "combinedOutput" in obj and isinstance(obj["combinedOutput"], str):
            return obj["combinedOutput"]
        for value in obj.values():
            found = find_combined_output(value)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = find_combined_output(item)
            if found:
                return found
    return ""


def main() -> int:
    skip_package = "--skip-package" in sys.argv[1:]
    ensure_oci_archive()
    session = DaggerSession()

    variables: dict[str, object] = {
        "repo": session.query(
            "query($path: String!) { host { directory(path: $path) { id } } }",
            {"path": str(REPO)},
        )["host"]["directory"]["id"],
        "oci": session.query(
            "query($path: String!) { host { file(path: $path) { id } } }",
            {"path": str(OCI_ARCHIVE)},
        )["host"]["file"]["id"],
        "cache": session.query(
            '{ cacheVolume(key: "lattica-cargo-target") { id } }',
            {},
        )["cacheVolume"]["id"],
        "reg_cache": session.query(
            '{ cacheVolume(key: "lattica-cargo-registry") { id } }',
            {},
        )["cacheVolume"]["id"],
        "git_cache": session.query(
            '{ cacheVolume(key: "lattica-cargo-git") { id } }',
            {},
        )["cacheVolume"]["id"],
    }
    var_decls = ["$oci: ID!", "$repo: ID!", "$cache: ID!", "$reg_cache: ID!", "$git_cache: ID!"]

    def container_chain(inner: str) -> str:
        return (
            "withDirectory(path: \"/src\", source: $repo, exclude: [\"target\", \"dist\"]) { "
            "withMountedCache(path: \"/usr/local/cargo/registry\", cache: $reg_cache) { "
            "withMountedCache(path: \"/usr/local/cargo/git\", cache: $git_cache) { "
            "withMountedCache(path: \"/target\", cache: $cache) { "
            "withWorkdir(path: \"/src\") { "
            "withEnvVariable(name: \"CARGO_TARGET_DIR\", value: \"/target\") { "
            "withEnvVariable(name: \"CARGO_INCREMENTAL\", value: \"0\") { "
            "withEnvVariable(name: \"CARGO_REGISTRIES_CRATES_IO_PROTOCOL\", value: \"sparse\") { "
            f"{inner}"
            "} } } } } } } }"
        )

    triple = subprocess.run(["rustc", "-vV"], capture_output=True, text=True, check=True).stdout
    host_triple = next(
        line.split(":", 1)[1].strip() for line in triple.splitlines() if line.startswith("host:")
    )

    steps: list[tuple[str, list[str]]] = [
        ("toolchain", ["bash", "-c", "rustup component add clippy rustfmt && rustc --version && cargo --version && cargo clippy --version && cargo fmt --version"]),
        ("fmt-check", ["cargo", "fmt", "--all", "--", "--check"]),
        (
            "clippy",
            [
                "cargo",
                "clippy",
                "--locked",
                "--workspace",
                "--all-targets",
                "--all-features",
                "--",
                "-D",
                "warnings",
            ],
        ),
        ("test", ["cargo", "test", "--locked", "--workspace"]),
        ("doc", ["cargo", "doc", "--locked", "--workspace", "--no-deps"]),
        (
            "release-build",
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "-p",
                "lattica-cli",
                "-p",
                "lattica-server",
                "-p",
                "lattica-worker",
            ],
        ),
    ]
    if not skip_package:
        steps.append(
            (
                "package-tarball",
                ["bash", "scripts/package.sh", "--target", host_triple, "--out", "dist/pkg"],
            )
        )

    executed: list[list[str]] = []
    for idx, (name, argv) in enumerate(steps, start=1):
        executed.append(argv)
        # Append the new leaf exec after the cached prefix chain.
        chain = wrap_container_steps(executed[:-1], f"withExec(args: {json.dumps(argv)}) {{ combinedOutput }}")
        query = (
            f"query({', '.join(var_decls)}) {{ container {{ "
            f"import(source: $oci, tag: {json.dumps(IMAGE_REF)}) {{ "
            f"{container_chain(chain)} }} }} }}"
        )
        print(f"[lattica-dagger] [{idx}/{len(steps)}] {name} ...", flush=True)
        try:
            data = session.query(query, variables)
        except RuntimeError as err:
            msg = str(err)
            print(msg[-6000:])
            print(f"[lattica-dagger] step {name} FAILED")
            return 1
        result = find_combined_output(data)
        lines = [line for line in result.splitlines() if line.strip()]
        print("\n".join(lines[-5:]) if lines else "  (ok)", flush=True)

    if skip_package:
        print("[lattica-dagger] CI passed (--skip-package; artifact export skipped)", flush=True)
        return 0

    out_dir = REPO / "dist" / "dagger-artifacts"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    vars_with_dest = dict(variables, dest=str(out_dir))
    export_chain = wrap_container_steps([argv for _, argv in steps], "directory(path: \"/src/dist\") { export(path: $dest) }")
    export_q = (
        f"query({', '.join(var_decls)}, $dest: String!) {{ container {{ "
        f"import(source: $oci, tag: {json.dumps(IMAGE_REF)}) {{ {container_chain(export_chain)} }} }} }}"
    )
    session.query(export_q, vars_with_dest)
    print(f"[lattica-dagger] CI passed. Packaged artifacts in {out_dir}", flush=True)
    for path in sorted(out_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(REPO)} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
