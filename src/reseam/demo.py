"""Repack the bundled Relay model using public ReSeam tools and verify the exported GLB."""

from __future__ import annotations

import argparse
import json
import struct
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .agent_tools.runner import run_tool
from .agent_tools.state import file_hash, load_snapshot, read_object, write_json

RELAY_SHA256 = "99d75dcb8af24f5dad03165168d06ccd461702c006a0ac3243fd4734a55cc943"
PROFILE = {"resolution": 1024, "gap_pixels": 16, "border_pixels": 8}
CAMERAS = [
    {"name": name, "azimuth": az, "elevation": el}
    for name, az, el in (("front", 0, 0), ("angle", 29, 15), ("back", 159, 20))
]
PAIRS = ("ear", "gauntlet", "boot")


def _state(result: dict[str, object]) -> dict[str, object]:
    return {key: result[key] for key in ("snapshot", "state_hash")}


def _verify_export(original: Path, packed: Path, asset: Path) -> dict[str, object]:
    """Compare face corners, not vertex counts. glTF can split vertices at UV seams."""
    before = load_snapshot(original).state.surface.mesh
    after = load_snapshot(packed).state.surface
    readback = trimesh.load(asset, force="mesh", process=False)
    if not isinstance(readback, trimesh.Trimesh):
        raise TypeError("DEMO_GLB_MESH_MISSING")
    points = readback.vertices[readback.faces]
    expected = before.vertices[before.faces]
    if points.shape != expected.shape or not np.array_equal(points, expected):
        raise ValueError("DEMO_GLB_FACE_CORNERS_CHANGED")
    visual = readback.visual
    if not isinstance(visual, TextureVisuals) or visual.uv is None:
        raise ValueError("DEMO_GLB_UV_MISSING")
    uv = np.asarray(visual.uv)[readback.faces]
    uv_error = float(np.max(np.abs(uv - after.uv[after.uv_faces])))
    if not np.isfinite(uv_error) or uv_error > 2 * np.finfo(np.float32).eps:
        raise ValueError("DEMO_GLB_UV_MISMATCH")
    if not isinstance(visual.material, PBRMaterial) or visual.material.baseColorTexture is None:
        raise ValueError("DEMO_GLB_TEXTURE_MISSING")
    texture = visual.material.baseColorTexture
    with Image.open(asset.parent / "texture/BaseColor_mip0.png") as image:
        if not np.array_equal(np.asarray(texture), np.asarray(image)):
            raise ValueError("DEMO_GLB_TEXTURE_MISMATCH")
    return {
        "face_corner_positions_equal": True,
        "faces": len(expected),
        "maximum_uv_round_trip_error": uv_error,
        "embedded_basecolor_identical": True,
    }


def run_demo(model: Path, output: Path) -> dict[str, object]:
    """Only use the example's face ranges on its exact geometry and authored texture."""
    model, output = model.resolve(), output.resolve()
    if file_hash(model) != RELAY_SHA256:
        raise ValueError("Use the bundled Relay sample for demo. Use diagnose for your own asset.")
    data = model.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    groups = cast(dict[str, list[int]], json.loads(data[20 : 20 + length])["extras"]["part_face_ranges"])
    output.mkdir(parents=True, exist_ok=False)
    log = output / "steps"
    log.mkdir()

    def step(folder: str, tool: str, request: dict[str, object]) -> dict[str, object]:
        path = log / f"{folder}.json"
        write_json(path, request)
        result = run_tool(tool, path, log / folder)
        if result.get("status") != "OK" or not result.get("execution_success"):
            reason = result.get("reason", result.get("status"))
            raise RuntimeError(f"{tool} failed ({reason}). See {log / folder / 'result.json'}")
        return result

    def inspect(folder: str, state: dict[str, object]) -> dict[str, object]:
        report = step(folder, "uv.inspect", {**state, "profile": PROFILE})
        if not report["metrics_verified"] or not report["geometry_passed"]:
            raise ValueError(f"Unverified geometry in {folder}")
        metrics = read_object(Path(str(report["metrics_report"])))
        return {
            **{
                key: report[key]
                for key in (
                    "uv_connected_charts",
                    "actual_independent_tiles",
                    "shared_group_count",
                    "unique_footprint",
                )
            },
            **cast(dict[str, object], metrics["global"]),
        }

    source = _state(step("import", "asset.import", {"path": str(model)}))
    before = inspect("initial", source)
    target = step("target", "material.target", {**source, "policy": "source_original"})["target"]
    cameras = {"mode": "basecolor", "size": 768, "cameras": CAMERAS}
    step("before", "view.render", {**source, **cameras, "target": target})
    for camera in CAMERAS:
        name = camera["name"]
        photos = log / "before"
        if file_hash(photos / f"{name}_original.png") != file_hash(photos / f"{name}_target.png"):
            raise ValueError("Frozen target changed the source appearance")

    # The first 16 triangles form one complete front cap on each generated part.
    # Keep the asymmetric shell, visor and chest plate independent.
    current = source
    for part in PAIRS:
        left, right = groups[f"left_{part}"][0], groups[f"right_{part}"][0]
        checked = step(
            f"check-{part}",
            "reuse.check_pair",
            {
                **current,
                "mode": "exact",
                "first_faces": list(range(left, left + 16)),
                "second_faces": list(range(right, right + 16)),
                "profile": PROFILE,
            },
        )
        current = _state(step(f"share-{part}", "reuse.apply", {**current, "proposal": checked["proposal"]}))

    # The display, badge and decorated caps need more pixels than the plain sides.
    decorated = ["shell", "visor", "plate", *(f"left_{part}" for part in PAIRS)]
    scales = {str(groups[part][0]): 1.85 for part in decorated}
    packed = _state(
        step(
            "pack",
            "uv.pack",
            {**current, "profile": PROFILE, "density_normalize": False, "face_density_scale": scales},
        )
    )
    after = inspect("final", packed)
    baked = step(
        "bake",
        "material.bake",
        {
            **packed,
            "mode": "basecolor_reuse",
            "target": target,
            "resolution": PROFILE["resolution"],
            "padding_pixels": 8,
        },
    )
    checked = step(
        "validate",
        "quality.validate",
        {
            **packed,
            "bake": baked["bake"],
            "render_size": 144,
            "mip_levels": [0, 1, 2],
            "geometry_profile": PROFILE,
        },
    )
    if checked["quality_accepted"] is not True:
        raise ValueError(f"BaseColor check failed. See {checked['validation']}")
    exported = step(
        "export",
        "asset.export",
        {**packed, "bake": baked["bake"], "validation": checked["validation"], "mode": "accepted"},
    )
    asset = Path(str(exported["asset"]))
    readback = _verify_export(Path(str(source["snapshot"])), Path(str(packed["snapshot"])), asset)
    if file_hash(model) != RELAY_SHA256:
        raise ValueError("Source was modified during the demo")
    step(
        "after",
        "view.render",
        {**packed, **cameras, "texture": str(asset.parent / "texture/BaseColor_mip0.png")},
    )
    report: dict[str, object] = {
        "status": "OK",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_sha256": RELAY_SHA256,
        "asset": str(asset),
        "asset_sha256": file_hash(asset),
        "before": before,
        "after": after,
        "readback": readback,
        "shared_front_caps": list(PAIRS),
        "frozen_source_preserved": True,
        "images": {label: str(log / label) for label in ("before", "after")},
        "scope": "basecolor_reuse",
        "validated_mips": [0, 1, 2],
        "numeric_quality_accepted": True,
        "full_pbr_passed": False,
        "gpu_verified": False,
        "human_reviewed": False,
        "validation": checked["validation"],
        "report": str(output / "summary.json"),
    }
    write_json(output / "summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run_demo(args.model, args.output)
    except (ValueError, OSError, RuntimeError, TypeError) as error:
        print(json.dumps({"status": "ERROR", "reason": str(error)}, ensure_ascii=False))
        raise SystemExit(1) from None
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
