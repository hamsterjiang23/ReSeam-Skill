"""Build a deterministic single-folder Agent Skill with a hash-checked source runtime."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import stat
import tomllib
import zipfile
from pathlib import Path, PurePosixPath
from typing import cast

from reseam.agent_tools.registry import TOOLS, describe, handler
from reseam.workflows.__main__ import COMMANDS

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ("LICENSE", "THIRD_PARTY.md", "licenses/OptCuts.txt", "native/foil-core/LICENSE")
WORKERS = (
    "agent_asset_worker",
    "agent_fbx_uv",
    "agent_pbr_binding",
    "agent_pack_worker",
    "agent_unwrap_worker",
    "artist_render_worker",
    "bake_variant_worker",
    "build_mikktspace",
    "pbr_comparison_scene_worker",
    "preflight_projection_worker",
    "triangle_identity_match",
    "workbench_convert",
)
# These are deliberately explicit. Scratch modules in the working tree must stay private.
MODULES = {
    "src/reseam": """
        __init__ asset_state cli contacts correspondence demo layout_types mesh pairing projection_bake
        raster reuse_members reuse_transform runtime surface_match surface_material texture types
        validation workbench workbench_agent workbench_materials
    """,
    "src/reseam/agent_tools": """
        __init__ alignment anomaly_views artist artist_review artist_web assets baselines color
        color_reuse color_tolerance compact_packing correspondence density encoding extra_uv
        foil_region geometry hard_edges manifold_variant material material_identity mesh_query
        mirror_asset mirror_identity mirror_pbr_reference multi_member normal_policy paired_domain
        part_labels partfield_worker parts parts_material pbr_projection pbr_reuse pbr_review
        preflight preflight_projection projected_source region_proposals regional_cut regions
        registry release reparameterize runner seam_plans seam_selection source_uv state
        symmetry_variant topology_preflight topology_restore uv_metrics views worker
    """,
    "src/reseam/backends": "__init__ blender_smart flatten_anything foil partuv_worker runner",
    "src/reseam/workflows": "__init__ __main__ parts report",
}
FOIL_CORE = "bvh fast_hash lib mesh pack parameterize segment visibility"
UI = ("app.js", "app.css", "package.json", "pnpm-lock.yaml", "index.html")
PUBLIC = (
    "SKILL.md",
    "install.py",
    "cli/install-manifest.json",
    "examples/relay.glb",
    "scripts/bootstrap.py",
    "scripts/build_foil.py",
    "scripts/reseam_run.py",
    "agents/openai.yaml",
    "references/production.md",
    "references/setup.md",
    "references/workflows.md",
    "references/templates/collect.json",
    "references/templates/preview-bake.json",
    "references/templates/preview-prepare.json",
    "references/templates/rebuild.json",
    "references/templates/report.json",
)


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def encode(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def _collect(base: Path, names: tuple[str, ...]) -> dict[str, bytes]:
    files = {base / key for key in names}
    if len(files) != len(names):
        raise ValueError("Duplicate entry in release list")
    output: dict[str, bytes] = {}
    for path in sorted(files):
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"Missing or unsafe file: {path}")
        name = path.relative_to(base).as_posix()
        if any(part.startswith(".") for part in path.relative_to(base).parts) or ".local." in name:
            raise ValueError(f"Private file in release: {name}")
        blob = path.read_bytes()
        if path.suffix != ".glb":
            text = blob.decode("utf-8")
            blob = text.replace("\r\n", "\n").encode()
        output[name] = blob
    return output


def _archive(files: dict[str, bytes]) -> bytes:
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("Archive contains ambiguous names")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, contents in sorted(files.items()):
            key = PurePosixPath(name)
            if not key.parts or key.is_absolute() or ".." in key.parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe name: {name}")
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, contents, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def assemble(root: Path) -> tuple[str, bytes, dict[str, object]]:
    skill = root / "skills/reseam"
    version = str(tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"])
    manifest = json.loads((skill / "cli/install-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != version or manifest.get("skill_name") != "reseam":
        raise ValueError("Skill name or release version mismatch")
    names = (
        *NOTICES,
        "pyproject.toml",
        "uv.lock",
        "configs/runtime.example.json",
        "native/foil-core/Cargo.toml",
        "native/foil_adapter/Cargo.toml",
        "native/foil_adapter/Cargo.lock",
        "native/foil_adapter/src/main.rs",
        "native/foil_adapter/src/bin/regional.rs",
        *(f"scripts/{name}.py" for name in WORKERS),
        *(f"{folder}/{name}.py" for folder, names in MODULES.items() for name in names.split()),
        *(f"native/foil-core/src/{name}.rs" for name in FOIL_CORE.split()),
        *(f"src/reseam/workbench_ui/{name}" for name in UI),
    )
    runtime = _collect(root, names)
    runtime["README.md"] = (
        b"# ReSeam runtime\n\nUse the parent Skill for setup and usage.\n"
        b"Source and notices: https://github.com/hamsterjiang23/ReSeam-Skill\n"
    )
    for name in TOOLS:
        if not callable(handler(name)):
            raise TypeError(f"Tool handler unavailable: {name}")
    catalog = {"tools": [describe(name) for name in TOOLS], "workflows": list(COMMANDS)}
    files = {key: sha(data) for key, data in runtime.items()}
    source_sha = sha(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
    inner = _archive(runtime)
    runtime_meta = {
        "schema_version": 1,
        "version": version,
        "source_sha256": source_sha,
        "archive_sha256": sha(inner),
        "files": files,
    }
    outer = _collect(skill, PUBLIC)
    outer.update({k: runtime[k] for k in NOTICES})
    outer["cli/runtime-source.zip"] = inner
    outer["cli/runtime-manifest.json"] = encode(runtime_meta)
    outer["cli/tool-catalog.json"] = encode(catalog)
    bundle = _archive({"reseam/" + k: v for k, v in outer.items()})
    summary: dict[str, object] = {
        "version": version,
        "filename": f"reseam-v{version}.zip",
        "sha256": sha(bundle),
        "bytes": len(bundle),
        "runtime_sha256": source_sha,
        "runtime_files": len(files),
        "skill_files": len(outer),
        "tools": len(TOOLS),
        "workflows": list(COMMANDS),
        "files": {k: sha(v) for k, v in sorted(outer.items())},
    }
    return version, bundle, summary


def verify(bundle: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(bundle)) as outer:
        names = outer.namelist()
        if (
            outer.testzip()
            or len({name.casefold() for name in names}) != len(names)
            or not all(name.startswith("reseam/") for name in names)
        ):
            raise ValueError("Invalid Skill file tree")
        for key in PUBLIC:
            if "reseam/" + key not in names:
                raise ValueError(f"Missing Skill file: {key}")
        meta = json.loads(outer.read("reseam/cli/runtime-manifest.json"))
        raw = outer.read("reseam/cli/runtime-source.zip")
        if sha(raw) != meta["archive_sha256"]:
            raise ValueError("Runtime archive digest mismatch")
        with zipfile.ZipFile(io.BytesIO(raw)) as inside:
            files = cast(dict[str, str], meta["files"])
            if set(files) != set(inside.namelist()) or len(files) != len(inside.namelist()):
                raise ValueError("Unexpected runtime files")
            for key, expected in files.items():
                if sha(inside.read(key)) != expected:
                    raise ValueError(f"Runtime source digest mismatch: {key}")


def build(destination: Path) -> dict[str, object]:
    _, bundle, summary = assemble(ROOT)
    verify(bundle)
    destination.mkdir(exist_ok=True, parents=True)
    filename = str(summary["filename"])
    for key, content in {
        filename: bundle,
        "SHA256SUMS.txt": f"{sha(bundle)}  {filename}\n".encode(),
        "release-manifest.json": encode(summary),
    }.items():
        path = destination / key
        if path.exists() and path.read_bytes() == content:
            continue
        with path.open("xb") as stream:
            stream.write(content)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    info = build(args.output)
    print(json.dumps({key: value for key, value in info.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
