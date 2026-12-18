"""Build the two optional Foil executables with a locked dependency graph."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path


def _linux(path: Path) -> str:
    absolute = path.resolve()
    if os.name == "nt":
        if len(absolute.drive) != 2:
            raise ValueError("Foil on Windows requires a local drive mounted by WSL.")
        return "/mnt/" + absolute.drive[0].lower() + absolute.as_posix()[2:]
    return absolute.as_posix()


def build_foil(root: Path, cache: Path, distro: str | None, *, offline: bool = False) -> dict[str, str]:
    """Use the host Rust toolchain on Linux or the selected WSL distribution on Windows."""
    if os.name == "nt" and not distro:
        raise ValueError("FOIL_REQUIRES_WSL: configure a distribution with Rust or use xatlas.")
    if os.name != "nt" and sys.platform != "linux":
        raise ValueError("Foil builds are supported on Linux and Windows with WSL.")
    inputs = root / "native"
    manifest = inputs / "foil_adapter/Cargo.toml"
    if not manifest.is_file():
        raise FileNotFoundError("FOIL_ADAPTER_SOURCE_MISSING")
    digest = hashlib.sha256()
    for path in sorted(inputs.rglob("*")):
        if path.is_file() and path.suffix in {".rs", ".toml", ".lock"} and "target" not in path.parts:
            digest.update(path.relative_to(inputs).as_posix().encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    target = cache / "tools" / "foil" / digest.hexdigest()[:20]
    target.mkdir(parents=True, exist_ok=True)
    # Overrides refer to Linux paths, including when launched through WSL.
    custom = [
        f"{key}={os.environ['RESEAM_' + key]}"
        for key in ("CARGO_HOME", "RUSTC")
        if os.environ.get("RESEAM_" + key)
    ]
    cargo = os.environ.get("RESEAM_CARGO", "cargo")
    prefix = ["wsl.exe", "-d", str(distro), "--exec"] if os.name == "nt" else []
    command = [
        *prefix,
        "env",
        *custom,
        cargo,
        "build",
        "--manifest-path",
        _linux(manifest),
        "--target-dir",
        _linux(target),
        "--release",
        "--locked",
        "--bins",
    ]
    if offline:
        command.append("--offline")
    process = subprocess.run(
        command,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1200,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    (target / "build.log").write_text(process.stdout, encoding="utf-8")
    bins = {
        "foil_binary": target / "release/reseam-foil",
        "foil_regional_binary": target / "release/regional",
    }
    if process.returncode != 0 or not all(path.is_file() for path in bins.values()):
        raise RuntimeError(f"FOIL_BUILD_FAILED: see {target / 'build.log'}")
    return {key: str(path.resolve()) for key, path in bins.items()}
