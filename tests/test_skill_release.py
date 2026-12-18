"""Contract tests for the downloadable Skill, independent of AI client credentials."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import pytest

from reseam import __version__
from reseam.agent_tools.registry import TOOLS
from reseam.demo import RELAY_SHA256
from reseam.workflows.__main__ import COMMANDS
from scripts.package_skill import ROOT, assemble, build, verify
from skills.reseam.install import install, release_files
from skills.reseam.scripts.bootstrap import (
    _safe_extract_tar_xz,
    read_runtime_manifest,
    resolve_or_extract_runtime,
    staging_folder,
)


@pytest.fixture(scope="module")
def release() -> bytes:
    version, bundle, metadata = assemble(ROOT)
    verify(bundle)
    assert version == __version__ == metadata["version"]
    assert metadata["sha256"] == hashlib.sha256(bundle).hexdigest()
    return bundle


@pytest.fixture
def extracted(tmp_path: Path, release: bytes) -> Path:
    folder = tmp_path / "解压 目录"
    with zipfile.ZipFile(io.BytesIO(release)) as package:
        package.extractall(folder)
    return folder / "reseam"


def test_publishable_inventory_and_catalog(release: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(release)) as package:
        paths = package.namelist()
        assert all(path.startswith("reseam/") for path in paths)
        assert [p for p in paths if p.endswith(".glb")] == ["reseam/examples/relay.glb"]
        assert hashlib.sha256(package.read("reseam/examples/relay.glb")).hexdigest() == RELAY_SHA256
        assert package.read("reseam/SKILL.md").startswith(b"---\nname: reseam\n")
        catalog = json.loads(package.read("reseam/cli/tool-catalog.json"))
        assert len(catalog["tools"]) == len(TOOLS)
        assert set(catalog["workflows"]) == set(COMMANDS)
        with zipfile.ZipFile(io.BytesIO(package.read("reseam/cli/runtime-source.zip"))) as runtime:
            paths += runtime.namelist()
            for path in ROOT.joinpath("src/reseam").rglob("*.py"):
                if "node_modules" not in path.parts:
                    assert path.relative_to(ROOT).as_posix() in runtime.namelist()
            for name in ("LICENSE", "licenses/OptCuts.txt", "native/foil-core/LICENSE"):
                assert package.read(f"reseam/{name}") == runtime.read(name)
        for name in paths:
            assert not set(Path(name).parts).intersection(
                {".git", ".venv", "node_modules", "__pycache__", "artifacts", "output", "tests", "docs"}
            )
            assert not name.endswith((".exe", ".so", ".pyd", ".dll", ".pt", ".png", ".local.json", ".env"))


def test_clean_rebuild_and_refuse_to_overwrite(tmp_path: Path, release: bytes) -> None:
    first = build(tmp_path)
    assert build(tmp_path) == first
    archive = tmp_path / str(first["filename"])
    assert archive.read_bytes() == release
    assert json.loads((tmp_path / "release-manifest.json").read_text(encoding="utf-8")) == first
    assert (tmp_path / "SHA256SUMS.txt").read_text() == f"{first['sha256']}  {first['filename']}\n"
    archive.write_bytes(b"custom")
    with pytest.raises(FileExistsError):
        build(tmp_path)
    assert archive.read_bytes() == b"custom"


def test_unlisted_scratch_files_are_never_distributed(tmp_path: Path, release: bytes) -> None:
    staging = tmp_path / "staging"
    with (
        zipfile.ZipFile(io.BytesIO(release)) as package,
        zipfile.ZipFile(io.BytesIO(package.read("reseam/cli/runtime-source.zip"))) as runtime,
    ):
        runtime.extractall(staging)
    shutil.copytree(ROOT / "skills/reseam", staging / "skills/reseam")
    (staging / "src/reseam/local_model.py").write_bytes(b"private")
    (staging / "skills/reseam/references/private.md").write_bytes(b"private")
    (staging / "configs/runtime.local.json").write_bytes(b"private")
    assert assemble(staging)[1] == release


@pytest.mark.parametrize(("client", "parent"), [("codex", ".agents"), ("claude", ".claude")])
def test_project_install_is_idempotent_and_preserves_changes(
    extracted: Path, tmp_path: Path, client: str, parent: str
) -> None:
    project = tmp_path / "美术 项目"
    skill = install(client, project, extracted)
    assert skill == project.resolve() / parent / "skills/reseam"
    assert release_files(skill) == release_files(extracted)
    assert install(client, project, extracted) == skill
    (skill / "SKILL.md").write_bytes(b"local changes")
    with pytest.raises(FileExistsError):
        install(client, project, extracted)
    assert (skill / "SKILL.md").read_bytes() == b"local changes"


def test_damaged_bundle_does_not_install_or_unpack(extracted: Path, tmp_path: Path) -> None:
    (extracted / "cli/runtime-source.zip").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="does not match"):
        install("codex", tmp_path, extracted)
    with pytest.raises(ValueError, match="RUNTIME_ARCHIVE_HASH_MISMATCH"):
        resolve_or_extract_runtime(extracted, tmp_path / "cache")
    assert not (tmp_path / ".agents").exists()
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("path", ["../escape", "/absolute", "C:/drive", "bad\\path", "a/./b"])
def test_invalid_path_in_manifest_is_rejected(extracted: Path, path: str) -> None:
    file = extracted / "cli/runtime-manifest.json"
    manifest = json.loads(file.read_bytes())
    manifest["files"][path] = "f" * 64
    file.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="INVALID_RUNTIME_PATH"):
        read_runtime_manifest(extracted)


@pytest.mark.parametrize("changed", ["src/reseam/cli.py", "src/reseam/unlisted.py"])
def test_read_only_check_then_refuse_modified_cache(extracted: Path, tmp_path: Path, changed: str) -> None:
    cache = tmp_path / "独立 缓存"
    root, digest, status = resolve_or_extract_runtime(extracted, cache, extract=False)
    assert (root, status) == (None, "not_extracted")
    assert not cache.exists()
    root, first_digest, status = resolve_or_extract_runtime(extracted, cache)
    assert root is not None and first_digest == digest and status == "extracted_cache"
    assert resolve_or_extract_runtime(extracted, cache) == (root, digest, "verified_cache")
    (root / changed).write_bytes(b"modified")
    assert resolve_or_extract_runtime(extracted, cache, extract=False) == (None, digest, "cache_modified")
    with pytest.raises(ValueError, match="CACHE_MODIFIED"):
        resolve_or_extract_runtime(extracted, cache)
    assert (root / changed).read_bytes() == b"modified"


def test_staging_cleanup_only_affects_own_directory(tmp_path: Path) -> None:
    user_file = tmp_path / "other"
    user_file.write_bytes(b"unchanged")
    with pytest.raises(RuntimeError, match="interrupted"), staging_folder(tmp_path, ".setup-") as work:
        (work / "payload").write_bytes(b"unpublished")
        raise RuntimeError("interrupted")
    assert list(tmp_path.iterdir()) == [user_file]
    assert user_file.read_bytes() == b"unchanged"
    with pytest.raises(ValueError, match="INVALID_STAGING_PREFIX"), staging_folder(tmp_path, "../"):
        pytest.fail("Invalid staging folder was opened")


@pytest.mark.skipif(os.name == "nt", reason="Portable Blender tar archives are Linux-only")
def test_blender_library_links_remain_usable(tmp_path: Path) -> None:
    archive = tmp_path / "libraries.tar.xz"
    with tarfile.open(archive, "w:xz") as tf:
        original = tarfile.TarInfo("blender/lib/libExample.so.1.0")
        original.size = 4
        tf.addfile(original, io.BytesIO(b"test"))
        alias = tarfile.TarInfo("blender/lib/libExample.so.1")
        alias.type = tarfile.SYMTYPE
        alias.linkname = "libExample.so.1.0"
        tf.addfile(alias)
    dest = tmp_path / "release"
    dest.mkdir()
    _safe_extract_tar_xz(archive, dest)
    assert (dest / "blender/lib/libExample.so.1").read_bytes() == b"test"


@pytest.mark.parametrize("link", [False, True])
def test_blender_distribution_rejects_outside_paths(tmp_path: Path, link: bool) -> None:
    archive = tmp_path / "outside.tar.xz"
    dest = tmp_path / "release"
    dest.mkdir()
    with tarfile.open(archive, "w:xz") as tf:
        member = tarfile.TarInfo("alias" if link else "../outside")
        if link:
            member.type = tarfile.SYMTYPE
            member.linkname = "../outside"
        tf.addfile(member)
    with pytest.raises((ValueError, tarfile.FilterError)):
        _safe_extract_tar_xz(archive, dest)
    assert not (tmp_path / "outside").exists()
