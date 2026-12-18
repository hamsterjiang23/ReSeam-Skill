"""Read-only mesh topology preflight to detect OptCuts timeout risks before unwrapping."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..mesh import DisjointSet
from ..types import FloatArray, IntArray
from .regional_cut import cut_region
from .state import check_deadline, require_snapshot, write_json


def _boundary_loop_stats(boundary_directed: list[tuple[int, int]]) -> tuple[int, int]:
    """Return (closed_loop_count, branching_or_open_vertex_count) for directed boundary edges."""
    if not boundary_directed:
        return 0, 0
    outgoing: dict[int, list[int]] = defaultdict(list)
    incoming: dict[int, int] = defaultdict(int)
    for start, end in boundary_directed:
        outgoing[start].append(end)
        incoming[end] += 1
    vertices = set(outgoing) | set(incoming)
    irregular = sum(1 for v in vertices if len(outgoing.get(v, ())) != 1 or incoming.get(v, 0) != 1)
    visited: set[tuple[int, int]] = set()
    loops = 0
    for edge in boundary_directed:
        if edge in visited:
            continue
        current = edge
        chain: set[int] = set()
        while current not in visited:
            visited.add(current)
            u, v = current
            chain.add(u)
            next_targets = outgoing.get(v, [])
            if len(next_targets) != 1:
                break
            nxt = (v, next_targets[0])
            if v == edge[0]:
                loops += 1
                break
            if v in chain:
                loops += 1
                break
            current = nxt
    return loops, irregular


def analyze_topology(
    vertices: FloatArray,
    faces: IntArray,
    *,
    original_face_ids: IntArray | None = None,
    original_vertex_ids: IntArray | None = None,
    tiny_closed_shell_max_faces: int = 16,
) -> dict[str, object]:
    """Inspect natural edge-connected components and OptCuts risk factors without welding vertices."""
    face_count = len(faces)
    if face_count == 0:
        raise ValueError("TOPOLOGY_PREFLIGHT_REQUIRES_NONEMPTY_FACES")
    orig_faces = (
        np.arange(face_count, dtype=np.int64)
        if original_face_ids is None
        else np.asarray(original_face_ids, dtype=np.int64)
    )
    orig_verts = (
        np.arange(len(vertices), dtype=np.int64)
        if original_vertex_ids is None
        else np.asarray(original_vertex_ids, dtype=np.int64)
    )
    tris = vertices[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    bbox_diag = float(np.linalg.norm(np.ptp(vertices[np.unique(faces)], axis=0))) if face_count else 0.0
    zero_area_threshold = max(bbox_diag * bbox_diag * 1e-18, 1e-24)
    zero_area_mask = areas <= zero_area_threshold

    edge_uses: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for local_face, tri in enumerate(faces):
        for corner in range(3):
            u, v = int(tri[corner]), int(tri[(corner + 1) % 3])
            key = (u, v) if u < v else (v, u)
            edge_uses[key].append((local_face, u, v))

    dsu = DisjointSet(face_count)
    for uses in edge_uses.values():
        first_face = uses[0][0]
        for other_face, _, _ in uses[1:]:
            dsu.union(first_face, other_face)

    groups: dict[int, list[int]] = defaultdict(list)
    for local_face in range(face_count):
        groups[dsu.find(local_face)].append(local_face)

    ordered_groups = sorted(groups.values(), key=lambda item: (-len(item), int(orig_faces[item[0]])))
    components: list[dict[str, object]] = []
    risk_components: list[dict[str, object]] = []
    suggested_opening_edges: list[list[int]] = []
    has_closed_shell = False
    has_nonmanifold = False
    has_orientation_conflict = False
    has_zero_area = False
    has_tiny_closed_shell = False

    for comp_id, local_ids in enumerate(ordered_groups):
        comp_edges: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        comp_verts: set[int] = set()
        for lf in local_ids:
            tri = faces[lf]
            comp_verts.update((int(tri[0]), int(tri[1]), int(tri[2])))
            for corner in range(3):
                u, v = int(tri[corner]), int(tri[(corner + 1) % 3])
                key = (u, v) if u < v else (v, u)
                comp_edges[key].append((lf, u, v))

        boundary_directed: list[tuple[int, int]] = []
        nonmanifold_count = 0
        orientation_conflict_count = 0
        interior_edges: list[tuple[float, tuple[int, int]]] = []
        for key, uses in comp_edges.items():
            if len(uses) == 1:
                boundary_directed.append((uses[0][1], uses[0][2]))
            elif len(uses) == 2:
                if uses[0][1] == uses[1][1] and uses[0][2] == uses[1][2]:
                    orientation_conflict_count += 1
                length = float(np.linalg.norm(vertices[key[1]] - vertices[key[0]]))
                interior_edges.append((length, key))
            else:
                nonmanifold_count += 1

        boundary_loops, boundary_irregular = _boundary_loop_stats(boundary_directed)
        v_count = len(comp_verts)
        e_count = len(comp_edges)
        f_count = len(local_ids)
        euler = v_count - e_count + f_count
        is_closed = len(boundary_directed) == 0 and nonmanifold_count == 0
        is_disk = (
            boundary_loops == 1
            and boundary_irregular == 0
            and nonmanifold_count == 0
            and orientation_conflict_count == 0
            and euler == 1
        )
        comp_zero_area = [int(orig_faces[lf]) for lf in local_ids if bool(zero_area_mask[lf])]

        reasons: list[str] = []
        if nonmanifold_count > 0:
            reasons.append("NONMANIFOLD_EDGES")
            has_nonmanifold = True
        if orientation_conflict_count > 0:
            reasons.append("ORIENTATION_CONFLICT_EDGES")
            has_orientation_conflict = True
        if comp_zero_area:
            reasons.append("ZERO_AREA_FACES")
            has_zero_area = True
        if is_closed:
            has_closed_shell = True
            if f_count <= tiny_closed_shell_max_faces:
                reasons.append("TINY_CLOSED_SHELL_OPTCUTS_TIMEOUT_RISK")
                has_tiny_closed_shell = True
            elif euler != 2:
                reasons.append("HIGH_GENUS_CLOSED_SURFACE")

        comp_opening_edges: list[list[int]] = []
        if is_closed and interior_edges:
            interior_edges.sort(key=lambda item: (item[0], item[1]))
            pick_count = len(interior_edges) if f_count <= 2 else min(2, len(interior_edges))
            for _, (u, v) in interior_edges[:pick_count]:
                edge_pair = sorted((int(orig_verts[u]), int(orig_verts[v])))
                comp_opening_edges.append(edge_pair)
                if f_count <= tiny_closed_shell_max_faces:
                    suggested_opening_edges.append(edge_pair)

        comp_record: dict[str, object] = {
            "component_id": comp_id,
            "face_count": f_count,
            "vertex_count": v_count,
            "edge_count": e_count,
            "boundary_edge_count": len(boundary_directed),
            "boundary_loops": boundary_loops,
            "boundary_irregular_vertices": boundary_irregular,
            "nonmanifold_edge_count": nonmanifold_count,
            "orientation_conflict_edge_count": orientation_conflict_count,
            "zero_area_face_count": len(comp_zero_area),
            "zero_area_faces": comp_zero_area[:32],
            "euler_characteristic": euler,
            "is_closed_shell": is_closed,
            "is_disk_like": is_disk,
            "risk_reasons": reasons,
            "suggested_opening_edges": comp_opening_edges,
            "sample_original_faces": [int(orig_faces[lf]) for lf in local_ids[:12]],
            "original_faces": [int(orig_faces[lf]) for lf in local_ids],
        }
        components.append(comp_record)
        if reasons:
            risk_components.append({
                "component_id": comp_id,
                "face_count": f_count,
                "euler_characteristic": euler,
                "is_closed_shell": is_closed,
                "risk_reasons": reasons,
                "suggested_opening_edges": comp_opening_edges,
            })

    multi_component_with_closed = len(components) > 1 and has_closed_shell
    optcuts_safe = not (
        has_nonmanifold
        or has_orientation_conflict
        or has_zero_area
        or has_tiny_closed_shell
        or multi_component_with_closed
    )

    if has_nonmanifold or has_orientation_conflict:
        recommended_action = "repair_nonmanifold_first"
        next_hint = (
            "Detected non-manifold or orientation-conflict edges. Re-import with "
            "repair_nonmanifold='split_fans' or separate the component before OptCuts."
        )
    elif has_zero_area:
        recommended_action = "remove_or_isolate_zero_area_faces"
        next_hint = (
            "Detected zero-area triangles. Re-import with remove_zero_area_faces=true (FBX) "
            "or repair_degenerate_faces=true, or unwrap with blender_minimum_stretch."
        )
    elif multi_component_with_closed or (has_tiny_closed_shell and len(components) > 1):
        recommended_action = "split_components_then_unwrap"
        next_hint = (
            "Region mixes multiple natural edge-connected components including closed shell(s), "
            "which frequently stalls OptCuts. Re-run uv.reparameterize with split_components=true "
            "(and preflight_topology=true)."
        )
    elif has_tiny_closed_shell:
        recommended_action = "add_minimal_opening_cut"
        next_hint = (
            "Tiny closed shell (Euler=2) can cause OptCuts to loop until timeout. "
            "Pass suggested_opening_edges as seam_edges or enable split_components=true."
        )
    else:
        recommended_action = "ok_run_optcuts"
        next_hint = "No blocking topology risk detected for OptCuts."

    return {
        "face_count": face_count,
        "component_count": len(components),
        "closed_shell_count": sum(1 for c in components if c["is_closed_shell"]),
        "disk_like_count": sum(1 for c in components if c["is_disk_like"]),
        "optcuts_safe": optcuts_safe,
        "multi_component_with_closed": multi_component_with_closed,
        "risk_components": risk_components,
        "recommended_action": recommended_action,
        "next_hint": next_hint,
        "suggested_opening_edges": suggested_opening_edges,
        "components": components,
    }


def check_topology(request: dict[str, object], output: Path, deadline: float) -> dict[str, object]:
    """Public read-only topology preflight tool bound to an immutable snapshot."""
    from .geometry import _face_list

    check_deadline(deadline)
    snapshot = require_snapshot(request)
    surface = snapshot.state.surface
    raw_faces = request.get("faces")
    if raw_faces is None:
        faces = tuple(range(len(surface.mesh.faces)))
    else:
        faces = _face_list(raw_faces, snapshot.state)
    seam_edges = request.get("seam_edges", [])
    tiny_limit = request.get("tiny_closed_shell_max_faces", 16)
    if type(tiny_limit) is not int or not 1 <= tiny_limit <= 256:
        raise ValueError("TINY_CLOSED_SHELL_MAX_FACES_INVALID")
    if seam_edges:
        cut = cut_region(surface, faces, seam_edges, deadline)
        analysis = analyze_topology(
            cut.surface.mesh.vertices,
            cut.surface.mesh.faces,
            original_face_ids=np.asarray(faces, dtype=np.int64),
            original_vertex_ids=cut.original_vertex_ids,
            tiny_closed_shell_max_faces=tiny_limit,
        )
        analysis["applied_seam_edges"] = [list(edge) for edge in cut.seam_edges]
    else:
        analysis = analyze_topology(
            surface.mesh.vertices,
            surface.mesh.faces[list(faces)],
            original_face_ids=np.asarray(faces, dtype=np.int64),
            original_vertex_ids=np.arange(len(surface.mesh.vertices), dtype=np.int64),
            tiny_closed_shell_max_faces=tiny_limit,
        )
        analysis["applied_seam_edges"] = []

    check_deadline(deadline)
    output.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "state_hash": snapshot.state_hash,
        "asset_id": snapshot.asset_id,
        **analysis,
    }
    write_json(output / "topology_check.json", report)
    # Compact response keeps face lists in topology_check.json to avoid flooding Agent context.
    summary_components = [
        {k: v for k, v in comp.items() if k != "original_faces"}
        for comp in analysis["components"]  # type: ignore[union-attr]
    ]
    return {
        "status": "OK",
        "execution_success": True,
        "state_hash": snapshot.state_hash,
        "asset_id": snapshot.asset_id,
        "face_count": analysis["face_count"],
        "component_count": analysis["component_count"],
        "closed_shell_count": analysis["closed_shell_count"],
        "optcuts_safe": analysis["optcuts_safe"],
        "risk_components": analysis["risk_components"],
        "recommended_action": analysis["recommended_action"],
        "next_hint": analysis["next_hint"],
        "suggested_opening_edges": analysis["suggested_opening_edges"],
        "components": summary_components,
        "report": str((output / "topology_check.json").resolve()),
    }
