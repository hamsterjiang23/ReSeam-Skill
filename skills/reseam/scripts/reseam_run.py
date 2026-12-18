"""One entry point for the ReSeam Skill. Only the Python standard library is required."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bootstrap

SKILL_ROOT = SCRIPT_DIR.parent

FAILURE_HINTS: dict[str, str] = {
    "OPTCUTS_TOPOLOGY_RISK": "Re-run uv.reparameterize with split_components=true, or repair non-manifold/zero-area faces first.",
    "TOOL_PROCESS_DEADLINE": "Run mesh.topology_check to inspect tiny closed shells; re-run with split_components=true or fallback to blender_minimum_stretch.",
    "UV_MISSING": "Pass initialize_uv='xatlas' to asset.import (or --initialize-uv xatlas in diagnose).",
    "BLENDER_MISSING": "Run `python -X utf8 scripts/reseam_run.py setup --with-blender` to install portable Blender 4.5.",
    "COMPACT_PACK_REQUIRES_SINGLE_MASTER_CHART": "Merge extra internal seams inside the shared group's master chart, or switch uv.pack backend to 'rectangles'.",
    "SURFACE_CORRESPONDENCE_REJECTED": "Original geometry sides differ too much; keep the part exclusive unless mirror geometry change is authorized.",
    "PACKED_GEOMETRY_REJECTED": "Re-run uv.pack with repair_packing_roundoff=true or increase gap_pixels (e.g. 8).",
}


def _env_for_runtime(
    cache: Path, source_sha: str | None, *, audit_provenance: bool = False
) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT", "UV_PROJECT", "VIRTUAL_ENV"):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["RESEAM_SKILL_ROOT"] = str(SKILL_ROOT)
    env["RESEAM_RUNTIME_CONFIG"] = str(bootstrap.runtime_config_path(cache))
    if not audit_provenance:
        env["RESEAM_FAST_PROVENANCE"] = "1"
    if source_sha:
        env["RESEAM_RUNTIME_SOURCE_SHA256"] = source_sha
    return env


def _require_ready_runtime(cache: Path, repo: Path | None) -> tuple[str, Path, str | None]:
    uv_bin = bootstrap._find_uv()
    if uv_bin is None:
        raise SystemExit(
            json.dumps(
                {
                    "status": "DEPENDENCY_MISSING",
                    "reason": "UV_MISSING",
                    "next_hint": "Run `python -X utf8 scripts/reseam_run.py setup` first.",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    runtime_root, source_sha, origin = bootstrap.resolve_or_extract_runtime(
        SKILL_ROOT, cache, repo=repo, extract=False
    )
    if runtime_root is None:
        raise SystemExit(
            json.dumps(
                {
                    "status": "DEPENDENCY_MISSING",
                    "reason": f"RUNTIME_NOT_READY:{origin}",
                    "next_hint": "Run `python -X utf8 scripts/reseam_run.py setup` to extract and sync the runtime.",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    python = runtime_root / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    if not python.is_file():
        raise FileNotFoundError("VENV_NOT_READY: run setup first")
    return uv_bin, runtime_root, source_sha


def _exec_python(
    uv_bin: str,
    runtime_root: Path,
    cache: Path,
    source_sha: str | None,
    code_or_args: list[str],
    *,
    audit_provenance: bool = False,
) -> tuple[int, str, str]:
    venv_python = (
        runtime_root / ".venv/Scripts/python.exe" if os.name == "nt" else runtime_root / ".venv/bin/python"
    )
    if venv_python.is_file():
        cmd = [str(venv_python), "-X", "utf8", *code_or_args]
    else:
        cmd = [
            uv_bin,
            "run",
            "--locked",
            "--no-dev",
            "--python",
            "3.11",
            "python",
            "-X",
            "utf8",
            *code_or_args,
        ]
    runtime_env = _env_for_runtime(cache, source_sha, audit_provenance=audit_provenance)
    runtime_env["PYTHONPATH"] = str(runtime_root / "src")
    proc = subprocess.run(
        cmd,
        cwd=runtime_root,
        env=runtime_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _attach_hint(result: dict[str, object]) -> dict[str, object]:
    if result.get("status") == "OK" or "next_hint" in result:
        return result
    reason = str(result.get("reason", ""))
    for prefix, hint in FAILURE_HINTS.items():
        if prefix in reason:
            result = {**result, "next_hint": hint}
            break
    return result


def _run_tool_cmd(
    uv_bin: str,
    runtime_root: Path,
    cache: Path,
    source_sha: str | None,
    tool_name: str,
    request_path: Path,
    output_dir: Path,
    *,
    audit_provenance: bool = False,
) -> tuple[int, dict[str, object]]:
    inline = (
        "import json, sys; from pathlib import Path; "
        "from reseam.agent_tools.runner import run_tool; "
        "res = run_tool(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])); "
        "print(json.dumps(res, ensure_ascii=False))"
    )
    code, out, err = _exec_python(
        uv_bin,
        runtime_root,
        cache,
        source_sha,
        ["-c", inline, tool_name, str(request_path.resolve()), str(output_dir.resolve())],
        audit_provenance=audit_provenance,
    )
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if lines:
        try:
            payload = json.loads(lines[-1])
            if isinstance(payload, dict):
                return code, _attach_hint(payload)
        except json.JSONDecodeError:
            pass
    return code or 1, {
        "status": "ERROR",
        "tool": tool_name,
        "reason": "RUNNER_EXECUTION_ERROR",
        "stdout_tail": out[-1000:],
        "stderr_tail": err[-1000:],
    }


def _cmd_diagnose(args: argparse.Namespace, cache: Path) -> int:
    uv_bin, runtime_root, source_sha = _require_ready_runtime(cache, args.repo)
    model = args.model.expanduser().resolve()
    if not model.is_file():
        print(
            json.dumps(
                {"status": "ERROR", "reason": f"MODEL_NOT_FOUND:{model}"}, ensure_ascii=False, indent=2
            )
        )
        return 1
    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    def write_req(name: str, data: dict[str, object]) -> Path:
        p = out_dir / f"{name}.request.json"
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return p

    # Step 1: asset.import
    import_req: dict[str, object] = {"path": str(model)}
    if args.initialize_uv:
        import_req["initialize_uv"] = args.initialize_uv
    if args.repair_nonmanifold:
        import_req["repair_nonmanifold"] = args.repair_nonmanifold
    if args.collect_normal_evidence:
        import_req["collect_normal_evidence"] = True
    if args.reference:
        import_req["reference"] = str(args.reference.expanduser().resolve())
    _, imp = _run_tool_cmd(
        uv_bin,
        runtime_root,
        cache,
        source_sha,
        "asset.import",
        write_req("01_import", import_req),
        out_dir / "01_import",
        audit_provenance=args.audit_provenance,
    )
    if imp.get("status") != "OK":
        summary = {"status": imp.get("status"), "failed_step": "asset.import", "result": imp}
        (out_dir / "diagnosis_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 1

    snapshot = str(imp["snapshot"])
    state_hash = str(imp["state_hash"])

    # Step 2: mesh.topology_check
    _, topo = _run_tool_cmd(
        uv_bin,
        runtime_root,
        cache,
        source_sha,
        "mesh.topology_check",
        write_req("02_topology", {"snapshot": snapshot, "state_hash": state_hash}),
        out_dir / "02_topology",
        audit_provenance=args.audit_provenance,
    )

    profile = {
        "resolution": args.resolution,
        "gap_pixels": args.gap_pixels,
        "border_pixels": args.border_pixels,
    }
    # Step 3: uv.inspect
    _, insp = _run_tool_cmd(
        uv_bin,
        runtime_root,
        cache,
        source_sha,
        "uv.inspect",
        write_req("03_inspect", {"snapshot": snapshot, "state_hash": state_hash, "profile": profile}),
        out_dir / "03_inspect",
        audit_provenance=args.audit_provenance,
    )

    # Step 4: view.render (checker + UV overview)
    _, views = _run_tool_cmd(
        uv_bin,
        runtime_root,
        cache,
        source_sha,
        "view.render",
        write_req(
            "04_views",
            {
                "snapshot": snapshot,
                "state_hash": state_hash,
                "mode": "checker",
                "size": args.size,
                "seams": True,
            },
        ),
        out_dir / "04_views",
        audit_provenance=args.audit_provenance,
    )

    # Step 5: view.anomaly_closeups
    closeup_req: dict[str, object] = {
        "snapshot": snapshot,
        "state_hash": state_hash,
        "size": args.size,
        "max_clusters": args.max_clusters,
    }
    if insp.get("status") == "OK" and isinstance(insp.get("report"), str):
        closeup_req["inspection_json"] = insp["report"]
    _, closeups = _run_tool_cmd(
        uv_bin,
        runtime_root,
        cache,
        source_sha,
        "view.anomaly_closeups",
        write_req("05_closeups", closeup_req),
        out_dir / "05_closeups",
        audit_provenance=args.audit_provenance,
    )

    steps = {
        "mesh.topology_check": topo,
        "uv.inspect": insp,
        "view.render": views,
        "view.anomaly_closeups": closeups,
    }
    failed = {key: value for key, value in steps.items() if value.get("status") != "OK"}
    summary = {
        "status": "ERROR" if failed else "OK",
        "failed_steps": failed,
        "model": str(model),
        "snapshot": snapshot,
        "state_hash": state_hash,
        "topology": {
            "face_count": topo.get("face_count"),
            "component_count": topo.get("component_count"),
            "closed_shell_count": topo.get("closed_shell_count"),
            "optcuts_safe": topo.get("optcuts_safe"),
            "recommended_action": topo.get("recommended_action"),
            "next_hint": topo.get("next_hint"),
            "risk_components": topo.get("risk_components"),
            "report": topo.get("report"),
        },
        "uv": {
            "profile": profile,
            "status": insp.get("status"),
            "chart_count": insp.get("chart_count"),
            "metrics_verified": insp.get("metrics_verified"),
            "actual_independent_tiles": insp.get("actual_independent_tiles"),
            "shared_group_count": insp.get("shared_group_count"),
            "geometry_passed": insp.get("geometry_passed"),
            "report": insp.get("report"),
        },
        "views": views.get("images"),
        "anomalies": {
            "total_anomalous_faces": closeups.get("total_anomalous_faces"),
            "rendered_cluster_count": closeups.get("rendered_cluster_count"),
            "overview_image": closeups.get("overview_image"),
            "clusters": closeups.get("clusters"),
            "report": closeups.get("report"),
        },
        "next_step": "Inspect views and anomalies.overview_image with your vision tool before deciding unwrap/merge/sharing strategy.",
    }
    (out_dir / "diagnosis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Override independent cache directory")
    parser.add_argument("--repo", type=Path, help="Override explicit ReSeam repository checkout")
    parser.add_argument(
        "--audit-provenance", action="store_true", help="Write full per-file source SHA-256 provenance"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Auto-install Core dependencies and run smoke verification")
    p_setup.add_argument("--blender", type=Path)
    p_setup.add_argument(
        "--with-blender", action="store_true", help="Download a verified Blender 4.5 if missing"
    )
    p_setup.add_argument("--with-mikk", action="store_true", help="Build the MikkTSpace tangent library")
    p_setup.add_argument(
        "--with-optcuts", action="store_true", help="Build OptCuts with CMake in Linux or WSL"
    )
    p_setup.add_argument(
        "--with-foil", action="store_true", help="Build the Foil executables in Linux or WSL"
    )
    p_setup.add_argument("--optcuts", type=Path)
    p_setup.add_argument("--skip-optcuts", action="store_true")
    p_setup.add_argument("--no-download", action="store_true")
    p_setup.add_argument("--skip-smoke", action="store_true")

    sub.add_parser("doctor", help="Fast read-only status check of Core dependencies")

    demo = sub.add_parser("demo", help="Repack and rebake the bundled example into a new folder")
    demo.add_argument("--output", type=Path, required=True)
    p_desc = sub.add_parser("describe", help="List available ReSeam tools or inspect one tool's schema")
    p_desc.add_argument("tool_name", nargs="?")

    p_tool = sub.add_parser("tool", help="Run any registered ReSeam JSON tool")
    p_tool.add_argument("tool_name")
    p_tool.add_argument("--request", type=Path, required=True)
    p_tool.add_argument("--output", type=Path, required=True)

    p_wf = sub.add_parser(
        "workflow", help="Run a high-level ReSeam workflow (rebuild/preview/collect/report)"
    )
    p_wf.add_argument("workflow_name", choices=("rebuild", "preview", "collect", "report"))
    p_wf.add_argument("--request", type=Path, required=True)
    p_wf.add_argument("--output", type=Path, required=True)

    p_diag = sub.add_parser(
        "diagnose", help="Import + topology preflight + UV inspect + views + anomaly closeups"
    )
    p_diag.add_argument("--model", type=Path, required=True)
    p_diag.add_argument("--output", type=Path, required=True)
    p_diag.add_argument("--reference", type=Path)
    p_diag.add_argument("--initialize-uv", choices=("xatlas",))
    p_diag.add_argument("--repair-nonmanifold", choices=("split_fans",))
    p_diag.add_argument("--collect-normal-evidence", action="store_true")
    p_diag.add_argument("--size", type=int, default=384)
    p_diag.add_argument("--max-clusters", type=int, default=4)
    p_diag.add_argument("--resolution", type=int, default=1024)
    p_diag.add_argument("--gap-pixels", type=float, default=8)
    p_diag.add_argument("--border-pixels", type=float, default=8)
    preview = sub.add_parser("uv-preview", help="Export a geometry and UV preview without source textures")
    preview.add_argument("--snapshot", type=Path, required=True)
    preview.add_argument("--state-hash", required=True)
    preview.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    cache = bootstrap.cache_base(args.cache)

    if args.command == "setup":
        if args.skip_optcuts and (args.with_optcuts or args.optcuts):
            parser.error("--skip-optcuts conflicts with an explicit OptCuts request")
        report = bootstrap.run_bootstrap(
            mode="install",
            skill_root=SKILL_ROOT,
            cache_dir=cache,
            repo=args.repo,
            blender_override=args.blender,
            optcuts_override=args.optcuts,
            skip_optcuts=args.skip_optcuts,
            with_blender=args.with_blender,
            with_mikk=args.with_mikk,
            with_optcuts=args.with_optcuts,
            with_foil=args.with_foil,
            no_download=args.no_download,
            run_smoke_flag=not args.skip_smoke,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["overall_status"] == "READY" else 1

    if args.command == "doctor":
        report = bootstrap.run_bootstrap(mode="check", skill_root=SKILL_ROOT, cache_dir=cache, repo=args.repo)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "uv-preview":
        uv_bin, runtime_root, source_sha = _require_ready_runtime(cache, args.repo)
        code, out, err = _exec_python(
            uv_bin,
            runtime_root,
            cache,
            source_sha,
            [
                "-m",
                "reseam.cli",
                "uv-preview",
                "--snapshot",
                str(args.snapshot.resolve()),
                "--state-hash",
                args.state_hash,
                "--output",
                str(args.output.resolve()),
            ],
        )
        if out:
            print(out, end="")
        if err:
            print(err, file=sys.stderr, end="")
        return code

    if args.command == "demo":
        uv_bin, runtime_root, source_sha = _require_ready_runtime(cache, args.repo)
        code, out, err = _exec_python(
            uv_bin,
            runtime_root,
            cache,
            source_sha,
            [
                "-m",
                "reseam.demo",
                "--model",
                str(SKILL_ROOT / "examples/relay.glb"),
                "--output",
                str(args.output.expanduser().resolve()),
            ],
            audit_provenance=args.audit_provenance,
        )
        if out:
            print(out, end="")
        if err:
            print(err, file=sys.stderr, end="")
        return code

    if args.command == "describe":
        uv_bin, runtime_root, source_sha = _require_ready_runtime(cache, args.repo)
        if args.tool_name:
            inline = (
                "import json, sys; from reseam.agent_tools.registry import describe; "
                "print(json.dumps(describe(sys.argv[1]), ensure_ascii=False, indent=2))"
            )
            code, out, err = _exec_python(
                uv_bin, runtime_root, cache, source_sha, ["-c", inline, args.tool_name]
            )
        else:
            inline = (
                "import json; from reseam.agent_tools.registry import TOOLS; "
                "print(json.dumps({k: v[2] for k, v in sorted(TOOLS.items())}, ensure_ascii=False, indent=2))"
            )
            code, out, err = _exec_python(uv_bin, runtime_root, cache, source_sha, ["-c", inline])
        if out:
            print(out, end="")
        if code != 0 and err:
            print(err, file=sys.stderr, end="")
        return code

    if args.command == "tool":
        uv_bin, runtime_root, source_sha = _require_ready_runtime(cache, args.repo)
        code, result = _run_tool_cmd(
            uv_bin,
            runtime_root,
            cache,
            source_sha,
            args.tool_name,
            args.request,
            args.output,
            audit_provenance=args.audit_provenance,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("execution_success", result.get("status") == "OK") else (code or 1)

    if args.command == "workflow":
        uv_bin, runtime_root, source_sha = _require_ready_runtime(cache, args.repo)
        code, out, err = _exec_python(
            uv_bin,
            runtime_root,
            cache,
            source_sha,
            [
                "-m",
                "reseam.workflows",
                args.workflow_name,
                "--request",
                str(args.request.resolve()),
                "--output",
                str(args.output.resolve()),
            ],
            audit_provenance=args.audit_provenance,
        )
        if out:
            print(out, end="")
        if code != 0 and err:
            print(err, file=sys.stderr, end="")
        return code

    if args.command == "diagnose":
        return _cmd_diagnose(args, cache)

    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(json.dumps({"status": "ERROR", "reason": str(error)}, ensure_ascii=False))
        raise SystemExit(1) from None
