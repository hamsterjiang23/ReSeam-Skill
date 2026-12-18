"""Install an extracted ReSeam release into one assistant's personal or project skill folder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if __package__:
    from .scripts.bootstrap import staging_folder
else:
    sys.path.insert(0, str(ROOT / "scripts"))
    from bootstrap import staging_folder  # pyright: ignore[reportMissingImports]

CLIENTS = {"codex": ".agents", "claude": ".claude"}


def release_files(directory: Path) -> dict[str, str]:
    """Exclude local interpreter caches. Never follow a link from a downloaded folder."""
    inventory: dict[str, str] = {}
    for path in directory.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Links are not supported in the Skill directory.")
        if not path.is_file() or "__pycache__" in path.parts or path.name in {".DS_Store", "Thumbs.db"}:
            continue
        inventory[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return inventory


def install(client: str, parent: Path, source: Path = ROOT) -> Path:
    """Copy once and verify the copy. Leave existing user customizations intact."""
    target = parent.resolve() / CLIENTS[client] / "skills" / "reseam"
    files = release_files(source)
    if not {
        "SKILL.md",
        "cli/runtime-manifest.json",
        "cli/runtime-source.zip",
        "scripts/reseam_run.py",
        "examples/relay.glb",
    } <= set(files):
        raise ValueError(
            "Use the extracted release ZIP. For a source checkout run scripts/package_skill.py first."
        )
    manifest = json.loads((source / "cli/runtime-manifest.json").read_text(encoding="utf-8"))
    if files["cli/runtime-source.zip"] != manifest["archive_sha256"]:
        raise ValueError("The runtime archive does not match this release.")
    if target.is_symlink():
        raise FileExistsError(f"Refusing to replace a link at {target}")
    if target.exists():
        if target.is_dir() and release_files(target) == files:
            return target
        raise FileExistsError(
            f"Move the existing Skill to a backup outside the skills directory first: {target}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with staging_folder(target.parent, ".install-") as staged:
        for name in files:
            dest = staged / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, dest)
        if release_files(staged) != files:
            raise ValueError("Skill files changed during installation.")
        os.rename(staged, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", choices=CLIENTS)
    parser.add_argument("--project", type=Path, help="Install in this project instead of your home directory")
    args = parser.parse_args()
    try:
        target = install(args.client, args.project or Path.home())
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Installation failed: {error}\n")
    print(f"Installed {target / 'SKILL.md'}")
    trigger = "$reseam" if args.client == "codex" else "/reseam"
    print(f"Open a new session and try {trigger} Run the bundled Relay demo in a new folder.")


if __name__ == "__main__":
    main()
