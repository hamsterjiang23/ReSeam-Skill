"""Local executable discovery and bounded subprocess execution."""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def linux_path(path: Path) -> str:
    value = path.resolve().as_posix()
    if len(value) > 1 and value[1] == ":":
        return "/mnt/" + value[0].lower() + value[2:]
    return value


def runtime_config_path(root: Path) -> Path:
    override = os.environ.get("RESEAM_RUNTIME_CONFIG")
    if override and override.strip():
        return Path(override).expanduser().resolve()
    return root / "configs/runtime.local.json"


def read_runtime(root: Path) -> dict[str, Any]:
    path = runtime_config_path(root)
    if not path.exists():
        raise FileNotFoundError(f"Configure {path} (or configs/runtime.local.json); see configs/runtime.example.json")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def try_read_runtime(root: Path) -> dict[str, Any]:
    path = runtime_config_path(root)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_blender(
    root: Path,
    request: dict[str, object] | None = None,
    *,
    fallback: Path | None = None,
    require_exists: bool = True,
) -> Path:
    """Resolve Blender executable: explicit request -> runtime config -> env -> PATH -> optional fallback."""
    candidates: list[Path] = []
    if request is not None and request.get("blender") is not None:
        raw = request["blender"]
        if not isinstance(raw, str) or not raw.strip():
            raise TypeError("INVALID_BLENDER_PATH")
        path = Path(raw)
        if require_exists and not path.is_file():
            raise FileNotFoundError("BLENDER_MISSING:" + str(path))
        return path
    runtime = try_read_runtime(root)
    configured = runtime.get("blender")
    if isinstance(configured, str) and configured.strip():
        candidates.append(Path(configured))
    env_blender = os.environ.get("RESEAM_BLENDER")
    if env_blender and env_blender.strip():
        candidates.append(Path(env_blender))
    found = shutil.which("blender")
    if found:
        candidates.append(Path(found))
    if fallback is not None:
        candidates.append(fallback)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if not require_exists and candidates:
        return candidates[0]
    hint = str(candidates[0]) if candidates else "configure runtime.local.json['blender'] or pass blender"
    raise FileNotFoundError("BLENDER_MISSING:" + hint)


def resolve_mikktspace(root: Path, explicit: Path | None = None) -> Path:
    """Resolve official MikkTSpace shared library from explicit arg, env, runtime config, or repo default."""
    if explicit is not None:
        return explicit
    configured = os.environ.get("RESEAM_MIKKTSPACE_LIBRARY")
    if configured and configured.strip():
        return Path(configured)
    runtime = try_read_runtime(root)
    runtime_lib = runtime.get("mikk_library")
    if isinstance(runtime_lib, str) and runtime_lib.strip():
        return Path(runtime_lib)
    default = Path.home() / ".cache/reseam/tools/mikktspace"
    return default / ("mikktspace.dll" if os.name == "nt" else "libmikktspace.so")


def run_process(
    argv: list[str], folder: Path, timeout: float, cwd: Path | None = None, env: dict[str, str] | None = None
) -> float:
    if timeout <= 0:
        raise TimeoutError("BUDGET_EXHAUSTED")
    start = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "command.json").write_text(json.dumps(argv, ensure_ascii=False, indent=2), encoding="utf-8")
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"})
    environment.update(env or {})
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(argv, cwd=cwd, env=environment, stdout=log, stderr=subprocess.STDOUT)
            returncode = process.wait(timeout=timeout + (5 if argv[0] == "wsl" else 0))
        except subprocess.TimeoutExpired as error:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            else:
                process.kill()
            process.wait()
            raise TimeoutError("PROCESS_TIMEOUT") from error
    if returncode in (124, 137):
        raise TimeoutError("PROCESS_TIMEOUT")
    if returncode:
        raise RuntimeError(f"PROCESS_FAILED:{returncode}:{folder / 'process.log'}")
    return time.monotonic() - start


def wsl_command(
    runtime: dict[str, Any], argv: list[str], seconds: float, cwd: Path | None = None
) -> list[str]:
    if os.name != "nt":
        timeout_bin = shutil.which("timeout")
        if timeout_bin:
            return [timeout_bin, "--kill-after=2", str(max(0.1, seconds)), *argv]
        return list(argv)
    prefix = ["wsl", "-d", runtime.get("wsl_distro", "Ubuntu-22.04")]
    if cwd is not None:
        prefix += ["--cd", linux_path(cwd)]
    return prefix + ["--", "timeout", "--kill-after=2", str(max(0.1, seconds)), *argv]
