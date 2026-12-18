"""Install or inspect the ReSeam runtime using only the Python standard library."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import secrets
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import cast

SKILL_ROOT = Path(__file__).resolve().parents[1]


def _make_folder(parent: Path, prefix: str) -> Path:
    # On Windows a mode-0700 temp directory installs a private DACL. Moving it into
    # the project keeps that DACL and prevents a restricted assistant from reading it.
    folder = parent.resolve() / (prefix + secrets.token_hex(16))
    folder.mkdir(mode=0o755 if os.name == "nt" else 0o700)
    return folder


@contextmanager
def staging_folder(parent: Path, prefix: str) -> Iterator[Path]:
    """Stage in a unique sibling, inheriting the destination's Windows permissions."""
    if not prefix.startswith(".") or any(char in prefix for char in "/\\:"):
        raise ValueError("INVALID_STAGING_PREFIX")
    root = parent.resolve()
    staging = _make_folder(root, prefix)
    try:
        yield staging
    finally:
        if staging.exists():
            if staging.is_symlink() or staging.resolve().parent != root:
                raise ValueError("UNSAFE_STAGING_DIRECTORY")
            shutil.rmtree(staging)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _safe_rel(value: str) -> PurePosixPath:
    pure = PurePosixPath(value)
    if (
        not value
        or not pure.parts
        or pure.is_absolute()
        or ".." in pure.parts
        or "\\" in value
        or ":" in value
        or value != pure.as_posix()
    ):
        raise ValueError(f"INVALID_RUNTIME_PATH:{value}")
    return pure


def cache_base(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    env = os.environ.get("RESEAM_CACHE") or os.environ.get("RESEAM_AUTO_UV_CACHE")
    if env and env.strip():
        return Path(env).expanduser().resolve()
    return (Path.home() / ".cache/reseam").resolve()


def runtime_config_path(cache: Path) -> Path:
    env = os.environ.get("RESEAM_RUNTIME_CONFIG")
    if env and env.strip():
        return Path(env).expanduser().resolve()
    return cache / "runtime.local.json"


def load_install_manifest(skill_root: Path = SKILL_ROOT) -> dict[str, object]:
    path = skill_root / "cli/install-manifest.json"
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def read_runtime_manifest(skill_root: Path = SKILL_ROOT) -> dict[str, object] | None:
    path = skill_root / "cli/runtime-manifest.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("INVALID_RUNTIME_MANIFEST")
    files = raw.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("INVALID_RUNTIME_MANIFEST_FILES")
    for name, digest in files.items():
        if not isinstance(name, str) or not _is_digest(digest):
            raise ValueError("INVALID_RUNTIME_MANIFEST_ENTRY")
        _safe_rel(name)
    if not _is_digest(raw.get("source_sha256")) or not _is_digest(raw.get("archive_sha256")):
        raise ValueError("INVALID_RUNTIME_MANIFEST_DIGEST")
    expected = _sha256_bytes(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    if expected != raw["source_sha256"]:
        raise ValueError("RUNTIME_MANIFEST_HASH_MISMATCH")
    return cast(dict[str, object], raw)


def _runtime_dir_matches(root: Path, manifest: dict[str, object]) -> bool:
    if not root.is_dir() or root.is_symlink():
        return False
    resolved = root.resolve()
    files = cast(dict[str, str], manifest["files"])
    for rel, expected in files.items():
        target = root.joinpath(*_safe_rel(rel).parts)
        try:
            if (
                target.is_symlink()
                or not target.resolve().is_relative_to(resolved)
                or not target.is_file()
                or _sha256_file(target) != expected
            ):
                return False
        except OSError:
            return False
    # Unexpected importable files invalidate a release, even when manifest entries still match.
    for name in ("src", "scripts", "native"):
        for path in (root / name).rglob("*"):
            if path.is_symlink():
                return False
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.relative_to(root).as_posix() not in files
            ):
                return False
    return True


def detect_dev_repo(skill_root: Path = SKILL_ROOT) -> Path | None:
    if skill_root.name != "reseam" or skill_root.parent.name != "skills":
        return None
    candidate = skill_root.parent.parent
    if (
        (candidate / "pyproject.toml").is_file()
        and (candidate / "src/reseam/agent_tools/registry.py").is_file()
        and (candidate / "scripts/package_skill.py").is_file()
    ):
        return candidate.resolve()


def resolve_or_extract_runtime(
    skill_root: Path,
    cache: Path,
    *,
    repo: Path | None = None,
    extract: bool = True,
) -> tuple[Path | None, str | None, str]:
    """Return (runtime_root, source_sha256, origin_label)."""
    if repo is not None:
        resolved = repo.expanduser().resolve()
        if not (resolved / "pyproject.toml").is_file():
            raise FileNotFoundError(f"REPO_MISSING_PYPROJECT:{resolved}")
        return resolved, None, "explicit_repo"

    manifest = read_runtime_manifest(skill_root)
    if manifest is None:
        dev = detect_dev_repo(skill_root)
        if dev is not None:
            return dev, None, "dev_checkout"
        return None, None, "missing_runtime_source"

    source_sha = str(manifest["source_sha256"])
    dest = cache / "runtime" / source_sha[:20]
    if dest.is_symlink() or dest.parent.is_symlink():
        raise ValueError("UNSAFE_RUNTIME_CACHE_LINK")
    if dest.exists():
        if _runtime_dir_matches(dest, manifest):
            return dest, source_sha, "verified_cache"
        if not extract:
            return None, source_sha, "cache_modified"
        raise ValueError("CACHE_MODIFIED: use a new --cache directory or move the old one aside")

    if not extract:
        return None, source_sha, "not_extracted"

    archive_path = skill_root / "cli/runtime-source.zip"
    if not archive_path.is_file() or _sha256_file(archive_path) != manifest["archive_sha256"]:
        raise ValueError("RUNTIME_ARCHIVE_HASH_MISMATCH")

    files = cast(dict[str, str], manifest["files"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        members = zf.infolist()
        names = [m.filename for m in members]
        if len({n.casefold() for n in names}) != len(names) or set(names) != set(files):
            raise ValueError("RUNTIME_ARCHIVE_FILE_SET_MISMATCH")
        for member in members:
            _safe_rel(member.filename)
            if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"RUNTIME_ARCHIVE_NOT_REGULAR:{member.filename}")
            if _sha256_bytes(zf.read(member)) != files[member.filename]:
                raise ValueError(f"RUNTIME_FILE_HASH_MISMATCH:{member.filename}")
        with staging_folder(dest.parent, ".extract-") as staging:
            for member in members:
                target = staging.joinpath(*_safe_rel(member.filename).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))
            try:
                os.rename(staging, dest)
            except OSError:
                if not _runtime_dir_matches(dest, manifest):
                    raise
    return dest, source_sha, "extracted_cache"


def _find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    home = Path.home()
    candidates = [
        home / ".local/bin/uv.exe",
        home / ".cargo/bin/uv.exe",
        home / ".local/bin/uv",
        home / ".cargo/bin/uv",
    ]
    if os.name == "nt" and (local_app := os.environ.get("LOCALAPPDATA")):
        candidates.append(Path(local_app) / "Microsoft/WinGet/Links/uv.exe")
    for c in candidates:
        if c.is_file():
            return str(c.resolve())
    return None


def _run(
    argv: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 600,
) -> tuple[int, str]:
    merged = dict(os.environ)
    for key in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT"):
        merged.pop(key, None)
    merged["PYTHONNOUSERSITE"] = "1"
    merged.setdefault("PYTHONUTF8", "1")
    if env:
        merged.update(env)
    proc = subprocess.run(
        argv,
        cwd=cwd,
        env=merged,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    return proc.returncode, proc.stdout


def _probe_blender(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        code, out = _run([str(path), "--version"], timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if code != 0:
        return None
    for line in out.splitlines():
        if line.strip().lower().startswith("blender"):
            return line.strip()
    return None


def _candidate_blenders(
    explicit: Path | None,
    existing_cfg: dict[str, object],
    cache: Path,
    dev_repo: Path | None,
) -> list[Path]:
    cands: list[Path] = []
    if explicit is not None:
        cands.append(explicit)
    if isinstance(existing_cfg.get("blender"), str):
        cands.append(Path(str(existing_cfg["blender"])))
    if env := os.environ.get("RESEAM_BLENDER"):
        cands.append(Path(env))
    if dev_repo is not None:
        repo_cfg = dev_repo / "configs/runtime.local.json"
        if repo_cfg.is_file():
            try:
                data = json.loads(repo_cfg.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict) and isinstance(data.get("blender"), str):
                    cands.append(Path(str(data["blender"])))
            except (OSError, json.JSONDecodeError):
                pass
    exe = "blender.exe" if os.name == "nt" else "blender"
    tools_dir = cache / "tools"
    if tools_dir.is_dir():
        cands.extend(sorted(tools_dir.glob(f"blender*/{exe}"), reverse=True))
        cands.extend(sorted(tools_dir.glob(f"blender*/*/{exe}"), reverse=True))
    if found := shutil.which("blender"):
        cands.append(Path(found))
    if os.name == "nt":
        root = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
        cands.extend(sorted(root.glob("Blender */blender.exe"), reverse=True))
    elif sys.platform == "darwin":
        cands.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    seen: set[str] = set()
    unique: list[Path] = []
    for p in cands:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    resolved_dest = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            pure = PurePosixPath(member.filename)
            if pure.is_absolute() or ".." in pure.parts:
                raise ValueError(f"UNSAFE_ZIP_MEMBER:{member.filename}")
            target = (resolved_dest / Path(*pure.parts)).resolve()
            if not target.is_relative_to(resolved_dest):
                raise ValueError(f"UNSAFE_ZIP_ESCAPE:{member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                if stat.S_ISLNK(member.external_attr >> 16):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def _safe_extract_tar_xz(archive: Path, dest: Path) -> None:
    """Keep Blender's versioned library links inside the verified distribution."""
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("Use a current Python 3.11 patch release with tarfile.data_filter")
    with tarfile.open(archive, "r:xz") as tf:
        members = tf.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or "\\" in member.name:
                raise ValueError(f"UNSAFE_TAR_MEMBER:{member.name}")
        # The data filter also checks the resolved target of each link at extraction time.
        tf.extractall(dest, members=members, filter="data")


def _download_portable_blender(manifest: dict[str, object], cache: Path) -> Path:
    comp = cast(dict[str, object], cast(dict[str, object], manifest["components"])["blender"])
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows" and machine in {"amd64", "x86_64"}:
        url = str(comp["windows_x64_zip"])
        archive_suffix = ".zip"
        exe_name = "blender.exe"
    elif system == "linux" and machine in {"amd64", "x86_64"}:
        url = str(comp["linux_x64_tar_xz"])
        archive_suffix = ".tar.xz"
        exe_name = "blender"
    else:
        raise RuntimeError(
            f"AUTO_DOWNLOAD_UNSUPPORTED_PLATFORM:{system}/{machine}; install Blender 4.5 manually"
        )

    if not url.startswith("https://download.blender.org/"):
        raise ValueError(f"UNTRUSTED_BLENDER_URL:{url}")

    tools_dir = cache / "tools"
    tools_dir.mkdir(parents=True, exist_ok=True)
    target_dir = tools_dir / f"blender-{comp['recommended_version']}"
    with staging_folder(tools_dir, ".blender-dl-") as tmp:
        archive = Path(tmp) / f"blender{archive_suffix}"
        request = urllib.request.Request(url, headers={"User-Agent": "ReSeam/0.1.0"})
        with urllib.request.urlopen(request, timeout=300) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out)
        expected = comp.get(f"{system}_x64_sha256")
        if not _is_digest(expected) or _sha256_file(archive) != expected:
            raise ValueError("BLENDER_ARCHIVE_HASH_MISMATCH")
        extract_dir = Path(tmp) / "extracted"
        extract_dir.mkdir()
        if archive_suffix == ".zip":
            _safe_extract_zip(archive, extract_dir)
        else:
            _safe_extract_tar_xz(archive, extract_dir)
        found = [p for p in extract_dir.glob(f"*/{exe_name}") if p.is_file() and not p.is_symlink()]
        if len(found) != 1:
            raise RuntimeError("BLENDER_EXECUTABLE_NOT_FOUND_IN_ARCHIVE")
        if _probe_blender(found[0]) is None:
            raise RuntimeError("BLENDER_FAILED_TO_START: check shared libraries and executable permissions")
        root_dir = found[0].parent
        if target_dir.exists() or target_dir.is_symlink():
            raise FileExistsError(f"BLENDER_DIRECTORY_EXISTS:{target_dir}")
        os.rename(root_dir, target_dir)
    return target_dir / exe_name


def _detect_wsl_distros() -> list[str]:
    if os.name != "nt" or not shutil.which("wsl"):
        return []
    proc = subprocess.run(
        ["wsl", "-l", "-q"],
        capture_output=True,
        check=False,
        timeout=15,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if proc.returncode != 0:
        return []
    raw = proc.stdout
    text = (
        raw.decode("utf-16-le", errors="ignore") if b"\x00" in raw else raw.decode("utf-8", errors="ignore")
    )
    return [line.strip().lstrip("\ufeff") for line in text.splitlines() if line.strip().lstrip("\ufeff")]


def _linux_path(path: Path) -> str:
    value = path.resolve().as_posix()
    if len(value) > 1 and value[1] == ":":
        return "/mnt/" + value[0].lower() + value[2:]
    return value


def _find_c_compiler() -> str | None:
    for name in ("gcc", "clang", "cc"):
        if found := shutil.which(name):
            return found
    if os.name == "nt":
        for candidate in (
            Path("C:/msys64/ucrt64/bin/gcc.exe"),
            Path("C:/msys64/mingw64/bin/gcc.exe"),
            Path("C:/Program Files/LLVM/bin/clang.exe"),
        ):
            if candidate.is_file():
                return str(candidate)
    return None


def _run_smoke(uv_bin: str, runtime_root: Path, cfg_path: Path, cache: Path) -> dict[str, object]:
    """Exercise real OBJ import, topology checks and close-ups using synthetic geometry."""
    smoke_dir = _make_folder(cache, "smoke-")
    # Build a tiny valid OBJ: a 2-face planar quad + a 2-face degenerate-style closed double-sided cap.
    obj_path = smoke_dir / "smoke.obj"
    obj_path.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "v 2 0 0\nv 2.2 0 0\nv 2.1 0.2 0\n"
        "vt 0.05 0.05\nvt 0.45 0.05\nvt 0.45 0.45\nvt 0.05 0.45\n"
        "vt 0.6 0.1\nvt 0.9 0.1\nvt 0.62 0.13\n"
        "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
        "f 5/5 6/6 7/7\nf 5/5 7/7 6/6\n",
        encoding="utf-8",
    )
    script = (
        "import json, os, sys; from pathlib import Path; "
        "from reseam.agent_tools.runner import run_tool; "
        "out = Path(sys.argv[1]); obj = Path(sys.argv[2]); "
        "imp_req = out / 'imp.json'; imp_req.write_text(json.dumps({'path': str(obj)}), encoding='utf-8'); "
        "imp = run_tool('asset.import', imp_req, out / '01_import'); "
        "assert imp['status'] == 'OK', imp; "
        "snap = imp['snapshot']; h = imp['state_hash']; "
        "t_req = out / 'topo.json'; t_req.write_text(json.dumps({'snapshot': snap, 'state_hash': h}), encoding='utf-8'); "
        "topo = run_tool('mesh.topology_check', t_req, out / '02_topology'); "
        "assert topo['status'] == 'OK' and topo['optcuts_safe'] is False, topo; "
        "c_req = out / 'cl.json'; c_req.write_text(json.dumps({'snapshot': snap, 'state_hash': h, 'size': 192}), encoding='utf-8'); "
        "cl = run_tool('view.anomaly_closeups', c_req, out / '03_closeups'); "
        "assert cl['status'] == 'OK', cl; "
        "print(json.dumps({'import': imp['status'], 'topology_components': topo['component_count'], "
        "'optcuts_safe': topo['optcuts_safe'], 'recommended_action': topo['recommended_action'], "
        "'anomalous_faces': cl['total_anomalous_faces'], 'overview_image': cl['overview_image']}))"
    )
    env = {
        "PYTHONPATH": str(runtime_root / "src"),
        "RESEAM_RUNTIME_CONFIG": str(cfg_path),
        "RESEAM_FAST_PROVENANCE": "1",
    }
    code, out = _run(
        [uv_bin, "run", "--no-sync", "python", "-X", "utf8", "-c", script, str(smoke_dir), str(obj_path)],
        cwd=runtime_root,
        env=env,
        timeout=180,
    )
    if code != 0:
        return {"status": "FAILED", "output_tail": out[-1500:]}
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    try:
        parsed = json.loads(lines[-1])
        return {"status": "READY", "details": parsed}
    except (IndexError, json.JSONDecodeError):
        return {"status": "FAILED", "output_tail": out[-1500:]}


def _build_optcuts(cache: Path, spec: dict[str, object], distro: str | None) -> Path:
    """Fetch only the pinned source tree. A partial transfer never becomes the next build input."""
    repo = str(spec["repository"])
    commit = str(spec["commit"])
    if repo != "https://github.com/liminchen/OptCuts.git" or len(commit) != 40 or any(
        char not in "0123456789abcdef" for char in commit
    ):
        raise ValueError("INVALID_OPTCUTS_SOURCE")
    prefix = ["wsl.exe", "-d", str(distro), "--exec"] if os.name == "nt" else []

    def step(label: str, args: list[str], seconds: int) -> str:
        result, text = _run([*prefix, *args], timeout=seconds, env={"GIT_TERMINAL_PROMPT": "0"})
        if result:
            raise RuntimeError(f"OPTCUTS_{label}_FAILED: {text[-1200:]}")
        return text.strip()

    home = cache / "tools/optcuts"
    source = home / f"source-{commit[:12]}"
    build = home / "build"
    if any(path.is_symlink() for path in (source, build, home)):
        raise ValueError("INVALID_OPTCUTS_DIRECTORY")
    home.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        with staging_folder(home, ".fetch-") as temp:
            stage = Path(temp) / "checkout"
            work = _linux_path(stage)
            step("INIT", ["git", "init", "--quiet", work], 30)
            step("FETCH", ["git", "-C", work, "fetch", "--depth=1", "--no-tags", repo, commit], 1200)
            step("CHECKOUT", ["git", "-C", work, "checkout", "--detach", commit], 300)
            os.rename(stage, source)
    src, dest = _linux_path(source), _linux_path(build)
    if step("HEAD", ["git", "-C", src, "rev-parse", "HEAD"], 30) != commit:
        raise ValueError("OPTCUTS_COMMIT_MISMATCH")
    step("VERIFY", ["git", "-C", src, "diff", "--quiet", "HEAD", "--"], 120)
    step("CONFIGURE", ["cmake", "-S", src, "-B", dest, "-DCMAKE_BUILD_TYPE=Release"], 900)
    step("BUILD", ["cmake", "--build", dest, "--parallel", "2"], 1200)
    result = build / "OptCuts_bin"
    if not result.is_file() or result.is_symlink():
        raise FileNotFoundError("OPTCUTS_BUILD_OUTPUT_MISSING")
    return result.resolve()


def run_bootstrap(
    *,
    mode: str = "install",
    skill_root: Path = SKILL_ROOT,
    cache_dir: Path | None = None,
    repo: Path | None = None,
    blender_override: Path | None = None,
    optcuts_override: Path | None = None,
    skip_optcuts: bool = False,
    with_blender: bool = False,
    with_mikk: bool = False,
    with_optcuts: bool = False,
    with_foil: bool = False,
    no_download: bool = False,
    run_smoke_flag: bool = True,
) -> dict[str, object]:
    """Check or install all Core dependencies and emit a structured JSON setup report."""
    install = mode == "install"
    cache = cache_base(cache_dir)
    if install:
        cache.mkdir(parents=True, exist_ok=True)
    cfg_path = runtime_config_path(cache)
    existing_cfg: dict[str, object] = {}
    if cfg_path.is_file():
        loaded = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        if not isinstance(loaded, dict):
            raise ValueError("INVALID_RUNTIME_CONFIGURATION")
        existing_cfg = loaded

    manifest = load_install_manifest(skill_root)
    dev_repo = detect_dev_repo(skill_root)
    components: dict[str, dict[str, object]] = {}
    updated_cfg = dict(existing_cfg)

    # 1. uv
    uv_bin = _find_uv()

    if uv_bin is None:
        components["uv"] = {
            "status": "NEEDS_SYSTEM_ACTION",
            "reason": "uv not found in PATH",
            "hint": "Install uv from https://docs.astral.sh/uv/getting-started/installation/ and re-run setup.",
        }
    else:
        _, uv_ver = _run([uv_bin, "--version"], timeout=15)
        components["uv"] = {"status": "READY", "path": uv_bin, "version": uv_ver.strip()}

    # 2. Runtime source + Python 3.11 + locked venv
    runtime_root, source_sha, origin = resolve_or_extract_runtime(
        skill_root, cache, repo=repo, extract=install
    )
    if runtime_root is None:
        components["runtime"] = {
            "status": "NOT_INSTALLED" if not install else "FAILED",
            "origin": origin,
            "source_sha256": source_sha,
        }
    elif uv_bin is None:
        components["runtime"] = {
            "status": "NEEDS_SYSTEM_ACTION",
            "root": str(runtime_root),
            "origin": origin,
            "reason": "Requires uv to sync Python 3.11 environment",
        }
    else:
        venv_python = (
            runtime_root / ".venv/Scripts/python.exe"
            if os.name == "nt"
            else runtime_root / ".venv/bin/python"
        )
        if install:
            offline_flag = ["--offline"] if no_download else []
            find_code, _ = _run(
                [uv_bin, "python", "find", "3.11", *offline_flag], cwd=runtime_root, timeout=30
            )
            if find_code == 0:
                py_code, py_out = 0, ""
            elif no_download:
                py_code, py_out = 1, "Python 3.11 not found locally (--no-download)."
            else:
                py_code, py_out = _run([uv_bin, "python", "install", "3.11"], cwd=runtime_root, timeout=300)

            # Do not prune an existing developer environment when launched from a checkout.
            # Python 3.11 on some Windows locales reads editable .pth files using
            # the local code page. Load the verified src tree directly in release installs.
            keep = ["--inexact"] if origin in {"dev_checkout", "explicit_repo"} else ["--no-install-project"]
            base_cmd = [uv_bin, "sync", "--locked", "--no-dev", "--python", "3.11", *offline_flag, *keep]
            sync_code, sync_out = _run(base_cmd, cwd=runtime_root, timeout=600) if py_code == 0 else (1, "")
            extras_status = "NOT_INSTALLED"
            if py_code == 0 and sync_code == 0 and venv_python.is_file():
                extras_cmd = [
                    *base_cmd,
                    "--extra",
                    "compression",
                    "--extra",
                    "reports",
                ]
                ex_code, _ = _run(extras_cmd, cwd=runtime_root, timeout=300)
                extras_status = "READY" if ex_code == 0 else "DEGRADED_OPTIONAL_EXTRAS"
                components["runtime"] = {
                    "status": "READY",
                    "root": str(runtime_root),
                    "origin": origin,
                    "source_sha256": source_sha,
                    "python": str(venv_python),
                    "optional_extras": extras_status,
                }
            else:
                components["runtime"] = {
                    "status": "FAILED",
                    "root": str(runtime_root),
                    "origin": origin,
                    "output_tail": (py_out + "\n" + sync_out)[-1500:],
                }
        else:
            ready = venv_python.is_file()
            if ready:
                status, _ = _run(
                    [
                        str(venv_python),
                        "-B",
                        "-X",
                        "utf8",
                        "-c",
                        "import numpy, PIL, scipy, shapely, trimesh, xatlas, reseam.agent_tools.registry",
                    ],
                    cwd=runtime_root,
                    env={"PYTHONPATH": str(runtime_root / "src")},
                    timeout=45,
                )
                ready = status == 0
            components["runtime"] = {
                "status": "READY" if ready else "NOT_INSTALLED",
                "root": str(runtime_root),
                "origin": origin,
                "source_sha256": source_sha,
                "python": str(venv_python) if ready else None,
            }

    # 3. Blender 4.5
    blender_found: Path | None = None
    blender_ver: str | None = None
    for cand in _candidate_blenders(blender_override, existing_cfg, cache, dev_repo):
        ver = _probe_blender(cand)
        if ver is not None:
            blender_found = cand.resolve()
            blender_ver = ver
            break
    if blender_found is None and install and with_blender and not no_download:
        try:
            downloaded = _download_portable_blender(manifest, cache)
            ver = _probe_blender(downloaded)
            if ver is None:
                raise RuntimeError("BLENDER_FAILED_TO_START: check Blender dependencies")
            blender_found = downloaded.resolve()
            blender_ver = ver
        except Exception as exc:  # noqa: BLE001 -- report actionable status and continue other components
            components["blender"] = {
                "status": "FAILED",
                "reason": str(exc),
                "hint": "Download portable Blender 4.5.11 manually and pass --blender <path>.",
            }
    if blender_found is not None:
        updated_cfg["blender"] = str(blender_found)
        components["blender"] = {"status": "READY", "path": str(blender_found), "version": blender_ver}
    elif "blender" not in components:
        components["blender"] = {
            "status": "NOT_INSTALLED",
            "hint": "Optional for UV inspection and the demo. Run setup --with-blender or setup --blender <path>.",
        }

    # 4. MikkTSpace (official tangent library for full PBR)
    lib_name = "mikktspace.dll" if os.name == "nt" else "libmikktspace.so"
    mikk_candidates: list[Path] = []
    if isinstance(existing_cfg.get("mikk_library"), str):
        mikk_candidates.append(Path(str(existing_cfg["mikk_library"])))
    if env_mikk := os.environ.get("RESEAM_MIKKTSPACE_LIBRARY"):
        mikk_candidates.append(Path(env_mikk))
    mikk_candidates.append(cache / "tools/mikktspace" / lib_name)

    mikk_found: Path | None = None
    for cand in mikk_candidates:
        if (
            cand.is_file()
            and (cand.parent / "mikktspace.c").is_file()
            and (cand.parent / "mikktspace.h").is_file()
        ):
            mikk_found = cand.resolve()
            break

    if mikk_found is None and install and with_mikk and not no_download and runtime_root and uv_bin:
        compiler = _find_c_compiler()
        build_script = runtime_root / "scripts/build_mikktspace.py"
        if compiler is None:
            components["mikktspace"] = {
                "status": "DEGRADED_NO_COMPILER",
                "reason": "No gcc/clang found; BaseColor and regular UV workflows still work.",
                "hint": "Install MinGW-w64 or LLVM clang for full PBR normal baking, then re-run setup.",
            }
        elif build_script.is_file():
            mikk_out = cache / "tools/mikktspace"
            code, out = _run(
                [
                    uv_bin,
                    "run",
                    "--no-sync",
                    "python",
                    "-X",
                    "utf8",
                    str(build_script),
                    "--output",
                    str(mikk_out),
                    "--cc",
                    compiler,
                ],
                cwd=runtime_root,
                timeout=180,
            )
            built = mikk_out / lib_name
            if code == 0 and built.is_file():
                mikk_found = built.resolve()
            else:
                components["mikktspace"] = {
                    "status": "FAILED",
                    "reason": "MikkTSpace build failed",
                    "output_tail": out[-1200:],
                }
    if mikk_found is not None:
        updated_cfg["mikk_library"] = str(mikk_found)
        components["mikktspace"] = {"status": "READY", "path": str(mikk_found)}
    elif "mikktspace" not in components:
        components["mikktspace"] = {"status": "NOT_INSTALLED"}

    # 5. OptCuts (Windows via WSL; Linux native; graceful degradation if no WSL)
    opt_cands: list[Path] = []
    if optcuts_override is not None:
        opt_cands.append(optcuts_override)
    if isinstance(existing_cfg.get("optcuts_binary"), str):
        opt_cands.append(Path(str(existing_cfg["optcuts_binary"])))
    opt_cands.append(cache / "tools/optcuts/build/OptCuts_bin")
    if dev_repo is not None:
        repo_cfg = dev_repo / "configs/runtime.local.json"
        if repo_cfg.is_file():
            try:
                data = json.loads(repo_cfg.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    if isinstance(data.get("optcuts_binary"), str):
                        opt_cands.append(Path(str(data["optcuts_binary"])))
                    if isinstance(data.get("wsl_distro"), str) and "wsl_distro" not in updated_cfg:
                        updated_cfg["wsl_distro"] = data["wsl_distro"]
            except (OSError, json.JSONDecodeError):
                pass

    native_needed = bool(
        with_foil
        or with_optcuts
        or any(p.is_file() for p in opt_cands)
        or updated_cfg.get("foil_binary")
        or updated_cfg.get("foil_regional_binary")
    )
    distros = _detect_wsl_distros() if os.name == "nt" and native_needed else []
    wsl_distro: str | None = None
    if os.name == "nt":
        preferred = updated_cfg.get("wsl_distro")
        if isinstance(preferred, str) and preferred in distros:
            wsl_distro = preferred
        elif distros:
            ubuntu = [d for d in distros if "ubuntu" in d.lower()]
            wsl_distro = ubuntu[0] if ubuntu else distros[0]
        if wsl_distro:
            updated_cfg["wsl_distro"] = wsl_distro

    opt_found = next((p.resolve() for p in opt_cands if p.is_file()), None)
    if skip_optcuts or (not with_optcuts and not opt_found):
        components["optcuts"] = {
            "status": "SKIPPED",
            "fallback": ["blender_minimum_stretch", "blender_abf", "blender_lscm", "xatlas"],
        }
    elif opt_found is not None and (os.name != "nt" or wsl_distro is not None):
        updated_cfg["optcuts_binary"] = str(opt_found)
        components["optcuts"] = {
            "status": "READY",
            "path": str(opt_found),
            "wsl_distro": wsl_distro,
        }
    elif os.name == "nt" and wsl_distro is None:
        components["optcuts"] = {
            "status": "DEGRADED_NO_WSL",
            "reason": "No WSL distribution detected on Windows; OptCuts requires WSL.",
            "fallback": ["blender_minimum_stretch", "blender_abf", "blender_lscm", "xatlas"],
            "hint": "Enable WSL (`wsl --install -d Ubuntu-22.04`) for OptCuts, or continue with Blender/xatlas.",
        }
    elif install and not no_download:
        spec = cast(dict[str, object], cast(dict[str, object], manifest["components"])["optcuts"])
        try:
            built_bin = _build_optcuts(cache, spec, wsl_distro)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            components["optcuts"] = {
                "status": "NEEDS_SYSTEM_ACTION",
                "reason": str(error)[-1500:],
                "wsl_distro": wsl_distro,
                "fallback": ["blender_minimum_stretch", "blender_abf", "blender_lscm", "xatlas"],
                "hint": "Check Git, CMake, a C++ compiler and OpenGL/X11 headers, or use --optcuts PATH.",
            }
        else:
            updated_cfg["optcuts_binary"] = str(built_bin)
            components["optcuts"] = {
                "status": "READY",
                "path": str(built_bin),
                "wsl_distro": wsl_distro,
                "commit": spec["commit"],
            }
    else:
        components["optcuts"] = {
            "status": "NOT_INSTALLED",
            "wsl_distro": wsl_distro,
            "fallback": ["blender_minimum_stretch", "blender_abf", "blender_lscm", "xatlas"],
        }

    if install and with_foil and runtime_root:
        try:
            from build_foil import build_foil

            binaries = build_foil(runtime_root, cache, wsl_distro, offline=no_download)
            updated_cfg.update(binaries)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            components["foil"] = {"status": "FAILED", "reason": str(error)}
    if "foil" not in components:
        ready = all(
            Path(str(updated_cfg.get(k, ""))).is_file() for k in ("foil_binary", "foil_regional_binary")
        )
        components["foil"] = {"status": "CONFIGURED" if ready else "NOT_INSTALLED"}
    for tool, fields in {
        "partuv": ("partuv_python", "partuv_config", "partfield_checkpoint", "partfield_sha256"),
        "partfield": ("partuv_python", "partfield_checkpoint", "partfield_sha256"),
        "flatten_anything": ("flatten_anything_python", "flatten_anything_root", "flatten_anything_addons"),
    }.items():
        missing = [key for key in fields if not updated_cfg.get(key)]
        components[tool] = {
            "status": "NOT_CONFIGURED" if missing else "CONFIGURED",
            "missing": missing,
            "execution_tested": False,
        }
    if install and (updated_cfg != existing_cfg or not cfg_path.exists()):
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cfg_path.parent, delete=False) as fp:
            json.dump(updated_cfg, fp, ensure_ascii=False, indent=2)
            fp.write("\n")
        os.replace(fp.name, cfg_path)

    # 6. End-to-end synthetic smoke test
    if install and run_smoke_flag and components["runtime"]["status"] == "READY" and uv_bin and runtime_root:
        components["smoke"] = _run_smoke(uv_bin, runtime_root, cfg_path, cache)
    else:
        components["smoke"] = {"status": "NOT_RUN"}

    core_ready = (
        components["uv"]["status"] == "READY"
        and components["runtime"]["status"] == "READY"
        and components["smoke"]["status"] != "FAILED"
    )
    required = {
        "blender": bool(with_blender or blender_override),
        "optcuts": bool(with_optcuts or optcuts_override),
        "mikktspace": with_mikk,
        "foil": with_foil,
    }
    unmet = [
        name
        for name, requested in required.items()
        if requested and components[name]["status"] not in {"READY", "CONFIGURED"}
    ]
    overall = "READY" if core_ready and not unmet else "INCOMPLETE"
    report: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": _utc_now(),
        "mode": mode,
        "overall_status": overall,
        "core_ready": core_ready,
        "unmet_requests": unmet,
        "cache_dir": str(cache),
        "runtime_config": str(cfg_path),
        "components": components,
    }
    if install:
        (cache / "setup-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report
