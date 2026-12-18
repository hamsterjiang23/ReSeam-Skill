"""ReSeam local command line."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from . import __version__
from .runtime import resolve_blender, try_read_runtime
from .workflows.__main__ import COMMANDS, check_dependencies, run_workflow


def doctor(root: Path) -> dict[str, object]:
    """Inspect installed tools without installing dependencies or starting a job."""
    from .agent_tools.registry import TOOLS, handler

    for name in TOOLS:
        handler(name)
    config = try_read_runtime(root)
    try:
        blender: str | None = str(resolve_blender(root))
    except FileNotFoundError:
        blender = None
    optional = {
        key: Path(str(config.get(key, ""))).is_file()
        for key in (
            "optcuts_binary",
            "foil_binary",
            "foil_regional_binary",
            "partfield_checkpoint",
            "partuv_config",
            "mikk_library",
        )
    }
    return {
        **check_dependencies(),
        "version": __version__,
        "tools": len(TOOLS),
        "workflows": list(COMMANDS),
        "blender": blender,
        "codex": shutil.which("codex"),
        "configured_files_present": optional,
        "external_executables_tested": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="reseam")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    commands = parser.add_subparsers(dest="command", required=True)
    tools_parser = commands.add_parser("tools", help="Immutable JSON agent operations")
    tool_commands = tools_parser.add_subparsers(dest="tool_command", required=True)
    tool_commands.add_parser("list")
    tool_describe = tool_commands.add_parser("describe")
    tool_describe.add_argument("tool_name")
    tool_run = tool_commands.add_parser("run")
    tool_run.add_argument("tool_name")
    tool_run.add_argument("--request", type=Path, required=True)
    tool_run.add_argument("--output", type=Path, required=True)
    commands.add_parser("doctor")
    workbench = commands.add_parser("workbench", help="Local ReSeam workbench with a Codex background worker")
    workbench.add_argument("--port", type=int, default=8765)
    workbench.add_argument("--data", type=Path)
    workbench.add_argument("--codex", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    workflow = commands.add_parser("workflow", help="Run a workflow with a JSON request")
    workflow.add_argument("operation", choices=COMMANDS)
    workflow.add_argument("--request", type=Path, required=True)
    workflow.add_argument("--output", type=Path, required=True)
    preview = commands.add_parser("uv-preview", help="Write a UV-only GLB from an immutable snapshot")
    preview.add_argument("--snapshot", type=Path, required=True)
    preview.add_argument("--state-hash", required=True)
    preview.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "tools":
        from .agent_tools.registry import TOOLS, describe
        from .agent_tools.runner import run_tool

        try:
            if args.tool_command == "list":
                tool_result = {"schema_version": 1, "tools": [describe(name) for name in TOOLS]}
            elif args.tool_command == "describe":
                tool_result = describe(args.tool_name)
            else:
                tool_result = run_tool(args.tool_name, args.request, args.output)
        except (ValueError, OSError) as error:
            tool_result = {"status": "ERROR", "reason": str(error), "execution_success": False}
        print(json.dumps(tool_result, ensure_ascii=False, indent=2, allow_nan=False))
        execution_success = tool_result.get("execution_success", tool_result.get("status", "OK") == "OK")
        if execution_success is not True:
            raise SystemExit(1)
        return
    if args.command == "uv-preview":
        from .agent_tools.state import file_hash, require_snapshot, write_json
        from .workbench_agent import uv_model

        try:
            snapshot = require_snapshot(
                {"snapshot": str(args.snapshot.resolve()), "state_hash": args.state_hash}
            )
            output = args.output.resolve()
            output.mkdir(parents=True, exist_ok=False)
            model = output / "uv-only.glb"
            uv_model(snapshot.root, model)
            receipt = {
                "scope": "uv_only",
                "status": "OK",
                "state_hash": snapshot.state_hash,
                "asset": str(model),
                "asset_sha256": file_hash(model),
                "material_verified": False,
            }
            write_json(output / "preview.json", receipt)
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
        except (OSError, ValueError, TypeError) as error:
            print(json.dumps({"status": "ERROR", "reason": str(error)}, ensure_ascii=False))
            raise SystemExit(1) from None
        return
    if args.command == "workbench":
        from .workbench import serve

        root = args.root.resolve()
        serve(root, args.data or Path.home() / ".local/share/reseam/workbench", args.port, args.codex)
    elif args.command == "doctor":
        print(json.dumps(doctor(root), ensure_ascii=False, indent=2))
    elif args.command == "workflow":
        result = run_workflow(args.operation, args.request, args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if not result.get("execution_success"):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
