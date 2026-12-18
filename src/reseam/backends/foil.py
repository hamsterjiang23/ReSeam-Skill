"""Read Foil's f64 result, retaining original topology and recording welded UV adjacency."""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from reseam.agent_tools.state import file_hash, read_object, write_json
from reseam.mesh import chart_labels, state_from_corner_uv
from reseam.runtime import linux_path, run_process, wsl_command
from reseam.types import IntArray, Mesh, MeshState

NATIVE = Path(__file__).resolve().parents[3] / "native"
COMMIT = "0ab1d816331d7870a829746404ef6e0852ccd86e"


def foil_config(request: dict[str, object]) -> dict[str, object]:
    weld = request.get("weld_positions", True)
    if not isinstance(weld, bool):
        raise TypeError("FOIL_WELD_POSITIONS_MUST_BE_BOOLEAN")
    for key, default, minimum in (("resolution", 2048, 1), ("margin_px", 8, 0)):
        value = request.get(key, default)
        if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= 2**32 - 1:
            raise ValueError("FOIL_INVALID_" + key.upper())
    return {
        "resolution": request.get("resolution", 2048), "margin_px": request.get("margin_px", 8),
        "weld_positions": weld, "sd_limit": 4.2, "rays_per_edge": 24,
        "max_split_depth": 4, "fast_mode": False,
    }


def import_foil(mesh: Mesh, raw: dict[str, object]) -> tuple[MeshState, IntArray]:
    positions = np.asarray(raw["positions"], dtype=np.float64)
    faces = np.asarray(raw["face_positions"])
    uv = np.asarray(raw["uvs"], dtype=np.float64)
    ids = np.asarray(raw["face_uvs"])
    if not np.array_equal(positions, mesh.vertices) or not np.array_equal(faces, mesh.faces):
        raise ValueError("FOIL_FACE_CORNER_IDENTITY_CHANGED")
    if (ids.dtype.kind not in "iu" or ids.shape != mesh.faces.shape or uv.ndim != 2
            or uv.shape[1] != 2 or not np.isfinite(uv).all() or ids.min() < 0 or ids.max() >= len(uv)):
        raise ValueError("FOIL_INVALID_UV_DATA")
    ids = ids.astype(np.int64, copy=False)
    corners = uv[ids]
    surface = state_from_corner_uv(mesh, corners, corner_ids=ids)
    if not np.array_equal(surface.uv[surface.uv_faces], corners):
        raise ValueError("FOIL_CORNER_UV_CHANGED")
    return surface, ids


def weld_audit(mesh: Mesh, ids: IntArray, native: Path) -> dict[str, int]:
    """Coincident geometric edges are candidates. Only shared native UV IDs prove UV adjacency."""
    _, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    vertex_map = inverse.reshape(-1).tolist()
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ei, (a, b) in enumerate(mesh.edges):
        va, vb = vertex_map[a], vertex_map[b]
        buckets[min(va, vb), max(va, vb)].append(ei)
    candidates = [indices for indices in buckets.values() if len(indices) > 1]
    joins: list[dict[str, list[int]]] = []
    for indices in candidates:
        # Check both endpoints and opposite orientation, without inferring joins by UV distance.
        by_pair: dict[tuple[int, int], tuple[int, int]] = {}
        for ei in indices:
            for face, corner in mesh.edge_faces[ei]:
                a, b = int(ids[face, corner]), int(ids[face, (corner + 1) % 3])
                other = by_pair.get((b, a))
                if other is not None and other[0] != ei:
                    joins.append({"edges": [other[0], ei], "faces": [other[1], face], "uv_ids": [a, b]})
                by_pair[a, b] = ei, face
    summary = {
        "input_vertices": len(mesh.vertices),
        "unique_positions": len(set(vertex_map)),
        "coincident_edge_buckets": len(candidates),
        "new_uv_adjacencies": len(joins),
    }
    write_json(native / "weld_audit.json", {
        **summary, "position_ids": vertex_map, "candidate_original_edge_ids": candidates,
        "joined_original_edges": joins, "scope": "Observed native UV joins only, no permission for reuse",
    })
    return summary


def run_foil(
    mesh: Mesh, request: dict[str, object], runtime: dict[str, object], native: Path, deadline: float,
) -> tuple[MeshState, dict[str, object]]:
    config = foil_config(request)
    binary = Path(str(runtime.get("foil_binary", NATIVE / "bin/reseam-foil")))
    if not binary.is_file():
        raise FileNotFoundError("FOIL_BINARY_MISSING: build native/foil_adapter with cargo --locked")
    config_path = native / "config.json"
    write_json(config_path, config)
    argv = [linux_path(p) for p in (binary, native / "input.obj", config_path, native)]
    seconds = deadline - time.monotonic()
    elapsed = run_process(wsl_command(runtime, argv, seconds), native, seconds)
    stats = read_object(native / "stats.json")
    raw = read_object(native / "raw.json")
    surface, ids = import_foil(mesh, raw)
    audit = weld_audit(mesh, ids, native)
    if not config["weld_positions"] and audit["new_uv_adjacencies"]:
        raise ValueError("FOIL_UNEXPECTED_WELD")
    write_native_obj(native / "output.obj", mesh, raw["uvs"], ids)
    peak = native / "peak-rss.txt"
    return surface, {
        **config, **audit, "stats": stats,
        "native_chart_count": stats["chart_count"], "original_edge_charts": len(np.unique(chart_labels(surface))),
        "core_seconds": float(str(stats["runtime_ms"])) / 1000, "process_seconds": elapsed,
        "native_peak_rss_kib": int(peak.read_text().split()[1]) if peak.exists() else None,
        "commit": COMMIT, "binary_sha256": file_hash(binary),
        "adapter_sha256": file_hash(NATIVE / "foil_adapter/src/main.rs"),
        "cargo_lock_sha256": file_hash(NATIVE / "foil_adapter/Cargo.lock"),
        "raw_sha256": file_hash(native / "raw.json"), "weld_audit_sha256": file_hash(native / "weld_audit.json"),
    }


def write_native_obj(path: Path, mesh: Mesh, uvs: object, ids: IntArray) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in mesh.vertices:
            stream.write("v " + " ".join(format(x, ".17g") for x in row) + "\n")
        for u, v in np.asarray(uvs, dtype=np.float64):
            stream.write(f"vt {u:.17g} {v:.17g}\n")
        for face, uv_face in zip(mesh.faces, ids, strict=True):
            refs = (f"{v+1}/{t+1}" for v, t in zip(face, uv_face, strict=True))
            stream.write("f " + " ".join(refs) + "\n")
