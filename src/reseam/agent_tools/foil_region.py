"""Foil on temporary indexed regions. All public edge and face IDs stay on the parent mesh."""

from __future__ import annotations

import heapq
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from ..mesh import make_mesh
from ..runtime import linux_path, run_process, try_read_runtime, wsl_command
from ..types import FloatArray, IntArray, Mesh, MeshState
from ..validation import jacobians
from .regional_cut import edge_selection
from .state import Snapshot, check_deadline, file_hash, read_object, write_json

Edge = tuple[int, int]
Record = dict[str, object]
Graph = dict[int, dict[int, float]]
ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Region:
    vertices: IntArray
    faces: tuple[int, ...]
    seams: tuple[Edge, ...]
    protected: dict[int, int]


def controls(
    request: dict[str, object], faces: tuple[int, ...], parent: Mesh
) -> tuple[tuple[Edge, ...], dict[int, int]]:
    if request.get("weld_positions", False) is not False:
        raise ValueError("REGIONAL_FOIL_CANNOT_WELD_ORIGINAL_VERTICES")
    if request.get("initial_uv", "geometry") != "geometry":
        raise ValueError("REGIONAL_FOIL_GEOMETRY_ONLY")
    if request.get("foil_strategy", "standard") not in ("standard", "part_disk"):
        raise ValueError("UNKNOWN_FOIL_STRATEGY")
    if "face_groups" in request or "forced_seams" in request:
        raise ValueError("USE_ORIGINAL_IDS_SEAM_EDGES_AND_FOIL_PROTECTED_SETS")
    sets = request.get("foil_protected_sets", [])
    if not isinstance(sets, list):
        raise TypeError("FOIL_PROTECTED_FACE_SETS_REQUIRED")
    domain = set(faces)
    membership: dict[int, int] = {}
    for group, values in enumerate(sets):
        if not isinstance(values, list) or len(values) < 2:
            raise ValueError("FOIL_PROTECTION_REQUIRES_TWO_OR_MORE_FACES")
        for f in values:
            if type(f) is not int or f not in domain or f in membership:
                raise ValueError("FOIL_PROTECTION_REQUIRES_DISJOINT_SELECTED_FACE_IDS")
            membership[f] = group
    seams = edge_selection(request.get("seam_edges", []), parent)
    indices = {edge: i for i, edge in enumerate(parent.edges)}
    for edge in seams:
        if not any(f in domain for f, _ in parent.edge_faces[indices[edge]]):
            raise ValueError("CUT_EDGE_OUTSIDE_REGION")
    return seams, membership


def protected_edges(mesh: Mesh, faces: tuple[int, ...], membership: dict[int, int]) -> set[Edge]:
    return {
        mesh.edges[index]
        for index, adj in enumerate(mesh.edge_faces)
        if len(adj) == 2
        and (a := faces[adj[0][0]]) in membership
        and membership.get(faces[adj[1][0]]) == membership[a]
    }


def unwrap(
    local: MeshState,
    ids: IntArray,
    faces: tuple[int, ...],
    request: dict[str, object],
    seams: tuple[Edge, ...],
    protected: dict[int, int],
    output: Path,
    deadline: float,
) -> tuple[MeshState, dict[str, object]]:
    from reseam.backends.foil import COMMIT, foil_config, import_foil
    from reseam.backends.runner import write_geometry

    runtime = try_read_runtime(ROOT)
    binary = Path(
        str(runtime.get("foil_regional_binary", ROOT / "native/bin/reseam-foil-regional"))
    ).resolve()
    if not binary.is_file():
        raise FileNotFoundError("FOIL_REGIONAL_BINARY_MISSING: build native/foil_adapter --bin regional")
    folder = output / "foil"
    folder.mkdir()
    write_geometry(folder / "input.obj", local)

    def original(a: int, b: int) -> Edge:
        u, v = int(ids[a]), int(ids[b])
        return min(u, v), max(u, v)

    forced = set(seams)
    pairs = [list(edge) for edge in local.mesh.edges if original(*edge) in forced]
    # Every unprotected triangle has a private label. A part ID must never be used as a lock.
    offset = max(protected.values(), default=-1) + 1
    groups = [protected.get(f, offset + i) for i, f in enumerate(faces)]
    config = foil_config({"weld_positions": False})
    settings = {
        "config": config,
        "strategy": request.get("foil_strategy", "standard"),
        "forced_seams": pairs,
        "face_groups": groups,
    }
    write_json(folder / "settings.json", settings)
    check_deadline(deadline)
    timeout = deadline - time.monotonic()
    seconds = run_process(
        wsl_command(runtime, [linux_path(binary), linux_path(folder)], timeout),
        folder,
        timeout,
        env={"RAYON_NUM_THREADS": "1"},
    )
    check_deadline(deadline)
    result, _ = import_foil(local.mesh, read_object(folder / "raw.json"))
    scores = cast(list[dict[str, object]], json.loads((folder / "scores.json").read_text(encoding="utf8")))
    expected = set(local.mesh.edges)
    observed: set[Edge] = set()
    cut = {local.mesh.edges[i] for i in result.seams}
    for row in scores:
        a, b = cast(list[int], row["edge"])
        if (a, b) not in expected:
            raise ValueError("UNKNOWN_FOIL_LOCAL_EDGE")
        observed.add((a, b))
        row["edge"] = list(original(a, b))
        if row["face_pair"] is not None:
            row["face_pair"] = [faces[i] for i in cast(list[int], row["face_pair"])]
        row["result_seam"] = (a, b) in cut
        cost, vis = float(str(row["cost"])), float(str(row["visibility"]))
        if not math.isfinite(cost) or cost < 0 or not 0 <= vis <= 1:
            raise ValueError("INVALID_FOIL_EDGE_SCORE")
    if observed != expected:
        raise ValueError("FOIL_EDGE_COVERAGE_MISMATCH")
    evidence = folder / "original_edges.json"
    write_json(evidence, scores)
    adapter = ROOT / "native/foil_adapter/src/bin/regional.rs"
    return result, {
        "foil": {
            "strategy": settings["strategy"],
            "config": config,
            "commit": COMMIT,
            "input_uv_omitted": True,
            "temporary_face_ids": list(faces),
            "temporary_original_vertex_ids": ids.tolist(),
            "process_seconds": seconds,
            "stats": read_object(folder / "stats.json"),
            "binary_sha256": file_hash(binary),
            "adapter_sha256": file_hash(adapter) if adapter.is_file() else None,
            "edge_scores": str(evidence.resolve()),
            "score_scope": "unit_radius_selected_region",
            "sha256": {
                name: file_hash(folder / name)
                for name in ("input.obj", "settings.json", "raw.json", "original_edges.json")
            },
        }
    }


def local_sd(surface: MeshState, faces: list[int]) -> FloatArray:
    """Symmetric Dirichlet distortion with scale normalized inside the given region."""
    corners = surface.uv[surface.uv_faces[faces]]
    area = float(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum()) / 2
    weight = float(surface.mesh.areas[faces].sum() / surface.mesh.areas.sum())
    if not (area > 0 and weight > 0):
        raise ValueError("ZERO_REGIONAL_AREA")
    sv = np.maximum(np.linalg.svd(jacobians(surface)[faces], compute_uv=False) / np.sqrt(area / weight), 1e-8)
    return np.asarray(0.5 * (sv**2 + sv**-2).sum(axis=1), dtype=np.float64)


def distances(graph: Graph, sources: set[int]) -> tuple[dict[int, float], dict[int, int]]:
    heap = [(0.0, v) for v in sorted(sources)]
    dist = {v: 0.0 for v in sources}
    parent: dict[int, int] = {}
    while heap:
        value, a = heapq.heappop(heap)
        if dist[a] != value:
            continue
        for b, cost in graph.get(a, {}).items():
            new = value + cost
            if new < dist.get(b, float("inf")):
                parent[b] = a
                dist[b] = new
                heapq.heappush(heap, (new, b))
    return dist, parent


def guided_paths(
    surface: MeshState,
    faces: list[int],
    evidence: Path,
    count: int,
    method: str,
    tips: list[int] | None = None,
) -> Record:
    """Join each tip to the nearest opening, without closing a cycle. Same tips for both cost rules."""
    if method not in {"foil", "length"}:
        raise ValueError("UNKNOWN_EDGE_COST")
    records = cast(list[Record], json.loads(evidence.read_text(encoding="utf-8")))
    mesh = surface.mesh
    patch = make_mesh(mesh.vertices, mesh.faces[faces])
    graph: Graph = {}
    length: Graph = {}
    for row in records:
        a, b = cast(list[int], row["edge"])
        d = float(str(row["unit_length"]))
        c = float(str(row["cost"])) if method == "foil" else d
        if a == b or not (0 < c < float("inf")) or not (0 < d < float("inf")):
            raise ValueError("INVALID_EDGE_LENGTH_OR_COST")
        for g, w in [(graph, c), (length, d)]:
            g.setdefault(a, {})[b] = w
            g.setdefault(b, {})[a] = w
    if {(a, b) for a, adj in graph.items() for b in adj if a < b} != set(patch.edges):
        raise ValueError("SCORES_DO_NOT_COVER_SELECTED_MESH")
    boundary = {patch.edges[i] for i, f in enumerate(patch.edge_faces) if len(f) == 1}
    existing = {mesh.edges[i] for i in surface.seams}.intersection(patch.edges) - boundary
    tree = {v for e in existing | boundary for v in e}
    if not tree:
        raise ValueError("OPENING_OR_BOUNDARY_REQUIRED")
    sd = local_sd(surface, faces)
    weights = mesh.areas[faces]
    vertices = patch.faces.ravel()
    support = np.bincount(vertices, weights=np.repeat(weights, 3))
    energy = np.bincount(vertices, weights=np.repeat(weights * np.log(np.maximum(sd / 2, 1.0)), 3))
    importance = np.divide(energy, support, out=np.zeros_like(energy), where=support > 0)
    paths: list[Record] = []
    for i in range(count):
        distance, _ = distances(length, tree)
        if tips is not None:
            tip = tips[i]
        else:
            tip = max(sorted(distance), key=lambda v: float(importance[v]) * distance[v])
        if tip not in distance:
            raise ValueError("TIP_IN_UNREACHABLE_COMPONENT")
        cost, parent = distances(graph, tree)
        chain = [tip]
        while chain[-1] not in tree:
            chain.append(parent[chain[-1]])
        tree.update(chain)
        paths.append(
            {
                "tip": tip,
                "energy": float(importance[tip]),
                "cost": cost[tip],
                "route_vertices": chain,
                "edges": [[min(a, b), max(a, b)] for a, b in itertools.pairwise(chain)],
            }
        )
    return {
        "rule": method,
        "existing": [list(edge) for edge in sorted(existing)],
        "paths": paths,
        "scores": str(evidence.resolve()),
        "scores_hash": file_hash(evidence),
    }


def cuts(plan: Record, count: int) -> list[list[int]]:
    paths = cast(list[Record], plan["paths"])
    if not 0 <= count <= len(paths):
        raise ValueError("INVALID_PATH_BUDGET")
    return sorted(
        [
            *cast(list[list[int]], plan["existing"]),
            *(e for path in paths[:count] for e in cast(list[list[int]], path["edges"])),
        ]
    )


def propose_paths(
    snap: Snapshot,
    faces: list[int],
    report: Path,
    count: int,
) -> dict[str, Record]:
    """Reread a bound scoring pass and use identical tip IDs for both cost rules."""
    if type(count) is not int or count < 0 or count > len(set(snap.state.surface.mesh.faces[faces].ravel())):
        raise ValueError("INVALID_PATH_BUDGET")
    record = read_object(report)
    if (
        record["faces"] != faces
        or read_object(report.parent / "request.json")["state_hash"] != snap.state_hash
    ):
        raise ValueError("STALE_FOIL_REGION")
    foil = cast(Record, record["foil"])
    evidence = Path(str(foil["edge_scores"]))
    if file_hash(evidence) != cast(Record, foil["sha256"])["original_edges.json"]:
        raise ValueError("STALE_FOIL_SCORES")
    # Tip selection uses geometric distances only, so compute the reference routes first.
    length = guided_paths(snap.state.surface, faces, evidence, count, "length")
    tips = [int(str(a["tip"])) for a in cast(list[Record], length["paths"])]
    return {"length": length, "foil": guided_paths(snap.state.surface, faces, evidence, count, "foil", tips)}
