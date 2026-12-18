"""Explicit regional parameterization with immutable original face identities."""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from ..asset_state import BudgetState, embed_region
from ..mesh import chart_labels, make_mesh, read_obj, state_from_corner_uv, write_obj
from ..runtime import linux_path, read_runtime, resolve_blender, run_process, wsl_command
from ..types import FloatArray, IntArray, MeshState
from . import foil_region
from .regional_cut import cut_region
from .state import check_deadline, file_hash, require_snapshot, save_snapshot, snapshot_result, write_json
from .topology_preflight import analyze_topology


def _blender_unwrap(
    local: MeshState, request: dict[str, object], output: Path, deadline: float,
) -> tuple[MeshState, dict[str, object]]:
    root = Path(__file__).resolve().parents[3]
    blender = resolve_blender(root, request)
    methods = {"blender_lscm": "CONFORMAL", "blender_abf": "ANGLE_BASED",
               "blender_minimum_stretch": "MINIMUM_STRETCH"}
    method = methods[str(request["backend"])]
    folder = output / "blender"
    folder.mkdir()
    source = folder / "input.npz"
    np.savez_compressed(source, vertices=local.mesh.vertices, faces=local.mesh.faces)
    worker = root / "scripts/agent_unwrap_worker.py"
    config = folder / "request.json"
    write_json(config, {"input": str(source.resolve()), "output": str(folder.resolve()), "method": method})
    argv = [str(blender), "--background", "--factory-startup", "--threads", "1", "--python-exit-code", "1",
            "--python", str(worker), "--", str(config.resolve())]
    write_json(folder / "command.json", argv)
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    check_deadline(deadline)
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            process.wait(timeout=max(.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as error:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=log, stderr=subprocess.STDOUT, check=False)
            else:
                process.kill()
            process.wait()
            raise TimeoutError("BLENDER_UNWRAP_TIMEOUT") from error
    if process.returncode:
        details = (folder / "process.log").read_text(encoding="utf-8", errors="replace")
        reason = next((line.strip() for line in details.splitlines() if "ValueError:" in line), "see process.log")
        raise ValueError("BLENDER_UNWRAP_FAILED:" + reason)
    check_deadline(deadline)
    with np.load(folder / "unwrapped.npz", allow_pickle=False) as arrays:
        if not np.array_equal(arrays["faces"], local.mesh.faces):
            raise ValueError("BLENDER_ORIGINAL_FACE_IDENTITY_CHANGED")
        if not np.allclose(arrays["vertices"], local.mesh.vertices, rtol=1e-6, atol=local.mesh.scale * 1e-7):
            raise ValueError("BLENDER_ORIGINAL_GEOMETRY_CHANGED")
        state = state_from_corner_uv(local.mesh, arrays["corner_uv"], corner_ids=arrays["corner_ids"])
    report = json.loads((folder / "backend.json").read_text(encoding="utf-8"))
    report.update({"executable": str(blender), "worker_sha256": file_hash(worker),
                   "input_sha256": file_hash(source), "output_sha256": file_hash(folder / "unwrapped.npz")})
    return state, report


def boundary_loop(faces: IntArray) -> list[int]:
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face in faces:
        for i in range(3):
            a, b = int(face[i]), int(face[(i+1) % 3])
            edges.setdefault((min(a,b),max(a,b)), []).append((a,b))
    boundary = [values[0] for values in edges.values() if len(values) == 1]
    if not boundary or any(len(values) > 2 for values in edges.values()):
        raise ValueError("HARMONIC_REQUIRES_MANIFOLD_DISK")
    outgoing = dict(boundary)
    if len(outgoing) != len(boundary):
        raise ValueError("HARMONIC_BOUNDARY_BRANCH")
    start = min(outgoing)
    result, vertex = [], start
    while vertex not in result:
        result.append(vertex)
        if vertex not in outgoing:
            raise ValueError("HARMONIC_BOUNDARY_OPEN")
        vertex = outgoing[vertex]
    if vertex != start or len(result) != len(boundary):
        raise ValueError("HARMONIC_MULTIPLE_BOUNDARIES_OR_COMPONENTS")
    vertices = np.unique(faces)
    if len(vertices)-len(edges)+len(faces) != 1:
        raise ValueError("HARMONIC_REQUIRES_DISK_EULER_CHARACTERISTIC")
    return result


def harmonic_uv(
    surface: MeshState, faces: tuple[int, ...], boundary_values: FloatArray | None = None,
) -> tuple[FloatArray, IntArray, list[int]]:
    """Uniform positive-weight Laplacian with a prescribed simple convex boundary."""
    selected = surface.mesh.faces[list(faces)]
    vertices = np.unique(selected)
    lookup = {int(v): i for i, v in enumerate(vertices)}
    loop = boundary_loop(selected)
    positions = surface.mesh.vertices[loop]
    lengths = np.linalg.norm(np.roll(positions, -1, axis=0)-positions, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("ZERO_LENGTH_BOUNDARY_EDGE")
    angles = np.concatenate(([0.], np.cumsum(lengths[:-1]))) / lengths.sum() * 2*np.pi
    boundary = np.column_stack((np.cos(angles), np.sin(angles))) if boundary_values is None else boundary_values
    if boundary.shape != (len(loop),2) or not np.isfinite(boundary).all():
        raise ValueError("INVALID_HARMONIC_BOUNDARY")
    uv = np.zeros((len(vertices), 2))
    boundary_ids = [lookup[v] for v in loop]
    uv[boundary_ids] = boundary
    neighbors: dict[int, set[int]] = {int(v): set() for v in vertices}
    for face in selected:
        for vertex in face:
            neighbors[int(vertex)].update(int(v) for v in face if v != vertex)
    inner = sorted(set(map(int, vertices))-set(loop))
    if inner:
        index = {v: i for i, v in enumerate(inner)}
        rows, cols, data = [], [], []
        rhs = np.zeros((len(inner), 2))
        for vertex in inner:
            i = index[vertex]
            rows.append(i); cols.append(i); data.append(float(len(neighbors[vertex])))
            for neighbor in neighbors[vertex]:
                if neighbor in index:
                    rows.append(i); cols.append(index[neighbor]); data.append(-1.)
                else:
                    rhs[i] += uv[lookup[neighbor]]
        matrix = csr_matrix((data, (rows, cols)), shape=(len(inner),len(inner)))
        uv[[lookup[v] for v in inner]] = np.asarray(spsolve(matrix, rhs), dtype=float)
    ids = np.asarray([[lookup[int(v)] for v in face] for face in selected], dtype=np.int64)
    return uv[ids], ids, loop


def _import_optcuts(local: MeshState, path: Path) -> MeshState:
    """Resolve full triangles, never weld coincident input vertex identities."""
    vertices, faces, uv, uv_faces = read_obj(path)
    if len(faces) != len(local.mesh.faces):
        raise ValueError("OPTCUTS_FACE_COUNT_CHANGED")
    # main.cpp saveInfo passes original F to TriMesh::saveAsMesh(F0). That
    # overload preserves geometry indices while UV indices may split. Its OBJ
    # writer uses scientific notation with the stream's default precision six.
    # Verify the explicit indices and serialized positions, then keep *input*
    # geometry. This does not weld coincident attribute vertices by position.
    if (vertices.shape == local.mesh.vertices.shape and np.array_equal(faces, local.mesh.faces)
            and np.allclose(vertices, local.mesh.vertices, rtol=5.1e-7, atol=1e-14)):
        return state_from_corner_uv(local.mesh, uv[uv_faces], corner_ids=uv_faces)
    # Other outputs require unambiguous full-triangle identity, never nearest
    # vertex welding. Unsupported reorderings remain explicit failures.
    scale = local.mesh.scale
    from scipy.spatial import KDTree
    tree = KDTree(local.mesh.vertices)
    domains = tree.query_ball_point(vertices, max(scale*1e-7,1e-12))
    source_lookup: dict[frozenset[int], list[int]] = {}
    for index, triangle in enumerate(local.mesh.faces):
        source_lookup.setdefault(frozenset(map(int, triangle)), []).append(index)
    corners = np.empty((len(faces),3,2))
    identities = np.empty((len(faces),3), dtype=np.int64)
    used: set[int] = set()
    for row, face in enumerate(faces):
        from itertools import product
        choices = [(original, combo) for combo in product(*(domains[int(v)] for v in face))
                   if len(set(combo)) == 3
                   for original in source_lookup.get(frozenset(combo), [])
                   if any(tuple(np.roll(local.mesh.faces[original], shift)) == combo for shift in range(3))]
        if len(choices) != 1 or choices[0][0] in used:
            raise ValueError("OPTCUTS_FACE_CORNER_IDENTITY_AMBIGUOUS")
        original, combo = choices[0]
        used.add(original)
        for ci, vertex in enumerate(local.mesh.faces[original]):
            source_corner = combo.index(int(vertex))
            corners[original,ci] = uv[uv_faces[row, source_corner]]
            identities[original,ci] = uv_faces[row, source_corner]
    return state_from_corner_uv(local.mesh, corners, corner_ids=identities)


def _unwrap_intrinsic_triangles(local: MeshState) -> MeshState:
    """Isometrically lay out each triangle in a tiny closed shell without welding or deleting faces."""
    vertices, faces = local.mesh.vertices, local.mesh.faces
    corners = np.zeros((len(faces), 3, 2), dtype=float)
    ids = np.arange(len(faces) * 3, dtype=np.int64).reshape(len(faces), 3)
    cursor_x = 0.0
    scale = max(float(local.mesh.scale), 1e-12)
    for row, face in enumerate(faces):
        tri = vertices[face]
        e0 = tri[1] - tri[0]
        e1 = tri[2] - tri[0]
        length = float(np.linalg.norm(e0))
        area2 = float(np.linalg.norm(np.cross(e0, e1)))
        if length <= 1e-15 or area2 <= 1e-24:
            raise ValueError("DEGENERATE_TRIANGLE_IN_TINY_SHELL")
        u1 = length / scale
        u2 = float(e0 @ e1) / (length * scale)
        v2 = area2 / (length * scale)
        pts = np.asarray([[0.0, 0.0], [u1, 0.0], [u2, v2]], dtype=float)
        shift_x = cursor_x - float(pts[:, 0].min())
        pts[:, 0] += shift_x
        pts[:, 1] -= float(pts[:, 1].min())
        corners[row] = pts
        cursor_x = float(pts[:, 0].max()) + 0.05
    return state_from_corner_uv(local.mesh, corners, corner_ids=ids)


def _run_backend_unwrap(
    local: MeshState,
    backend: str,
    initial_uv: str,
    request: dict[str, object],
    output: Path,
    deadline: float,
    foil_context: foil_region.Region | None = None,
) -> tuple[MeshState, dict[str, object]]:
    local_mesh = local.mesh
    info: dict[str, object] = {}
    output.mkdir(parents=True, exist_ok=True)
    if backend == "foil":
        if foil_context is None:
            raise ValueError("FOIL_REQUIRES_ORIGINAL_ID_MAPPING")
        return foil_region.unwrap(local, foil_context.vertices, foil_context.faces, request,
                                  foil_context.seams, foil_context.protected, output, deadline)
    if backend == "harmonic":
        corners, ids, loop = harmonic_uv(local, tuple(range(len(local_mesh.faces))))
        return state_from_corner_uv(local_mesh, corners, corner_ids=ids), {"boundary_vertices": loop}
    if backend in {"blender_lscm", "blender_abf", "blender_minimum_stretch"}:
        unwrapped, backend_report = _blender_unwrap(local, request, output, deadline)
        return unwrapped, {"blender": backend_report}
    if backend == "optcuts":
        root = Path(__file__).resolve().parents[3]
        runtime = read_runtime(root)
        binary = Path(runtime["optcuts_binary"])
        folder = output / "native"
        folder.mkdir()
        (folder / "output").mkdir()
        path = folder / "input.obj"
        used = np.unique(local_mesh.faces)
        compact = make_mesh(local_mesh.vertices[used], np.searchsorted(used, local_mesh.faces))
        source = state_from_corner_uv(compact, local.uv[local.uv_faces], corner_ids=local.uv_faces)
        if initial_uv == "geometry":
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for vertex in compact.vertices:
                    stream.write("v " + " ".join(format(float(x), ".17g") for x in vertex) + "\n")
                for face in compact.faces:
                    stream.write("f " + " ".join(str(int(v) + 1) for v in face) + "\n")
        else:
            write_obj(path, source)
        remaining = max(0.0, deadline - time.monotonic())
        check_deadline(deadline)
        command = wsl_command(
            runtime,
            [linux_path(binary), "100", linux_path(path.resolve()), "0.999", "1", "0", "4.1", "1", "0", "regional"],
            remaining,
            folder.resolve(),
        )
        run_process(command, folder, remaining, cwd=folder.resolve())
        outputs = list(folder.rglob("finalResult_mesh.obj"))
        if len(outputs) != 1:
            raise ValueError("OPTCUTS_OUTPUT_MISSING")
        imported = _import_optcuts(source, outputs[0])
        unwrapped = state_from_corner_uv(local_mesh, imported.uv[imported.uv_faces], corner_ids=imported.uv_faces)
        info.update(
            binary=str(binary),
            binary_sha256=file_hash(binary),
            input_sha256=file_hash(path),
            output_sha256=file_hash(outputs[0]),
            original_vertex_ids=used.tolist(),
        )
        return unwrapped, info
    raise ValueError("UNKNOWN_REPARAMETERIZATION_BACKEND")


def _unwrap_by_components(
    local: MeshState,
    original_faces: tuple[int, ...],
    original_vertex_ids: IntArray,
    backend: str,
    initial_uv: str,
    request: dict[str, object],
    output: Path,
    deadline: float,
    preflight: dict[str, object],
    foil_context: foil_region.Region | None = None,
) -> tuple[MeshState, list[dict[str, object]]]:
    """Unwrap each natural edge-connected component independently, safeguarding tiny closed shells."""
    local_mesh = local.mesh
    face_index_map = {orig_face: idx for idx, orig_face in enumerate(original_faces)}
    merged_corners = np.zeros((len(local_mesh.faces), 3, 2), dtype=float)
    merged_ids = np.zeros((len(local_mesh.faces), 3), dtype=np.int64)
    next_uv_id = 0
    cursor_x = 0.0
    component_reports: list[dict[str, object]] = []

    raw_components = preflight["components"]
    assert isinstance(raw_components, list)
    for comp in raw_components:
        assert isinstance(comp, dict)
        check_deadline(deadline)
        comp_id = int(comp["component_id"])
        comp_orig_faces = [int(f) for f in comp["original_faces"]]
        comp_local_ids = np.asarray([face_index_map[f] for f in comp_orig_faces], dtype=np.int64)
        sub_faces = local_mesh.faces[comp_local_ids]
        used_verts = np.unique(sub_faces)
        remapped_faces = np.searchsorted(used_verts, sub_faces)
        sub_mesh = make_mesh(local_mesh.vertices[used_verts], remapped_faces)
        sub_state = state_from_corner_uv(
            sub_mesh,
            local.uv[local.uv_faces[comp_local_ids]],
            corner_ids=local.uv_faces[comp_local_ids],
        )
        risk_reasons = list(comp.get("risk_reasons", []))
        comp_dir = output / f"component_{comp_id}"
        strategy = backend
        comp_detail: dict[str, object] = {}
        if backend == "optcuts" and "TINY_CLOSED_SHELL_OPTCUTS_TIMEOUT_RISK" in risk_reasons:
            # Tiny closed shells (e.g. 2-face Euler=2 caps) stall OptCuts; lay out intrinsically without deleting faces.
            unwrapped = _unwrap_intrinsic_triangles(sub_state)
            strategy = "intrinsic_tiny_closed_shell_fallback"
            comp_detail = {"fallback_reason": "TINY_CLOSED_SHELL_OPTCUTS_TIMEOUT_RISK"}
        else:
            sub_context = None if foil_context is None else foil_region.Region(
                original_vertex_ids[used_verts], tuple(comp_orig_faces), foil_context.seams, foil_context.protected)
            unwrapped, comp_detail = _run_backend_unwrap(
                sub_state, backend, initial_uv, request, comp_dir, deadline, sub_context)

        sub_uv = unwrapped.uv[unwrapped.uv_faces].copy()
        min_xy = sub_uv.min(axis=(0, 1))
        max_xy = sub_uv.max(axis=(0, 1))
        span = max(float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1]), 1e-12)
        sub_uv[..., 0] = sub_uv[..., 0] - float(min_xy[0]) + cursor_x
        sub_uv[..., 1] = sub_uv[..., 1] - float(min_xy[1])
        cursor_x = float(sub_uv[..., 0].max()) + max(span * 0.1, 0.05)

        unique_sub_ids, inverse = np.unique(unwrapped.uv_faces, return_inverse=True)
        merged_corners[comp_local_ids] = sub_uv
        merged_ids[comp_local_ids] = inverse.reshape(-1, 3) + next_uv_id
        next_uv_id += len(unique_sub_ids)

        component_reports.append({
            "component_id": comp_id,
            "face_count": len(comp_orig_faces),
            "strategy": strategy,
            "risk_reasons": risk_reasons,
            "result_chart_count": int(chart_labels(unwrapped).max()) + 1,
            "detail": comp_detail,
        })

    return state_from_corner_uv(local_mesh, merged_corners, corner_ids=merged_ids), component_reports


def reparameterize(request: dict[str, object], output: Path, deadline: float) -> dict[str, object]:
    from .geometry import _edited_metadata, _face_list, _packed, _profile, geometry_report
    check_deadline(deadline)
    snapshot = require_snapshot(request)
    raw = request.get("faces")
    if raw is None:
        raise ValueError("REGION_FACE_IDS_REQUIRED")
    faces = _face_list(raw, snapshot.state)
    base = snapshot.state
    if any(set(faces).intersection(g.first_faces+g.second_faces) for g in base.groups):
        raise ValueError("REPARAMETERIZE_SHARED_REGION_REQUIRES_UNSHARE")
    backend = str(request.get("backend", "harmonic"))
    initial_uv = str(request.get("initial_uv", "geometry" if backend == "foil" else "existing"))
    if initial_uv not in ("existing", "geometry"):
        raise ValueError("UNKNOWN_REPARAMETERIZATION_INITIAL_UV")
    pack_after = request.get("pack_after", True)
    if type(pack_after) is not bool:
        raise ValueError("PACK_AFTER_BOOLEAN_REQUIRED")
    preflight_topology = request.get("preflight_topology", False)
    if type(preflight_topology) is not bool:
        raise ValueError("PREFLIGHT_TOPOLOGY_BOOLEAN_REQUIRED")
    split_components = request.get("split_components", False)
    if type(split_components) is not bool:
        raise ValueError("SPLIT_COMPONENTS_BOOLEAN_REQUIRED")
    foil_context = None
    if backend == "foil":
        seams, protected = foil_region.controls(request, faces, base.surface.mesh)
        # Let Foil see both sides of a forced seam. Extra geometric splitting here
        # would turn it into two unrelated boundary edges before visibility scoring.
        cut = cut_region(base.surface, faces, [], deadline)
        foil_context = foil_region.Region(cut.original_vertex_ids, faces, seams, protected)
    else:
        if "foil_strategy" in request or "foil_protected_sets" in request:
            raise ValueError("FOIL_OPTIONS_REQUIRE_FOIL_BACKEND")
        cut = cut_region(base.surface, faces, request.get("seam_edges", []), deadline)
        seams = cut.seam_edges
    local_mesh, local = cut.surface.mesh, cut.surface
    record: dict[str,object] = {
        "backend": backend, "initial_uv": initial_uv, "faces": list(faces), "original_face_count": len(faces),
        "requested_seam_edges": [list(edge) for edge in seams],
        "temporary_original_vertex_ids": cut.original_vertex_ids.tolist(),
        "temporary_corner_vertex_ids": local_mesh.faces.tolist(),
        "old_region_chart_count": len(np.unique(chart_labels(base.surface)[list(faces)])),
        "preflight_topology": preflight_topology,
        "split_components": split_components,
    }
    output.mkdir(parents=True, exist_ok=True)

    preflight: dict[str, object] | None = None
    if preflight_topology or split_components:
        preflight = analyze_topology(
            local_mesh.vertices,
            local_mesh.faces,
            original_face_ids=np.asarray(faces, dtype=np.int64),
            original_vertex_ids=cut.original_vertex_ids,
        )
        record["topology_preflight"] = {
            k: v for k, v in preflight.items() if k != "components"
        } | {
            "components": [
                {ck: cv for ck, cv in comp.items() if ck != "original_faces"}
                for comp in preflight["components"]  # type: ignore[union-attr]
            ]
        }
        if backend == "optcuts" and preflight_topology and not preflight["optcuts_safe"] and not split_components:
            write_json(output / "reparameterization.json", record)
            return {
                "status": "REJECTED",
                "execution_success": True,
                "reason": "OPTCUTS_TOPOLOGY_RISK",
                "recommended_action": preflight["recommended_action"],
                "next_hint": preflight["next_hint"],
                "risk_components": preflight["risk_components"],
                "suggested_opening_edges": preflight["suggested_opening_edges"],
                "report": str(output / "reparameterization.json"),
            }

    if split_components and preflight is not None and (
        int(preflight["component_count"]) > 1  # type: ignore[arg-type]
        or (backend == "optcuts" and not preflight["optcuts_safe"])
    ):
        local, comp_reports = _unwrap_by_components(
            local, faces, cut.original_vertex_ids, backend, initial_uv, request, output, deadline, preflight, foil_context
        )
        record["component_unwraps"] = comp_reports
    else:
        local, backend_info = _run_backend_unwrap(local, backend, initial_uv, request, output, deadline, foil_context)
        if backend == "harmonic" and "boundary_vertices" in backend_info:
            loop = backend_info["boundary_vertices"]
            assert isinstance(loop, list)
            record["boundary_vertices"] = loop
            record["boundary_original_vertices"] = cut.original_vertex_ids[loop].tolist()
        else:
            record.update(backend_info)
    check_deadline(deadline)
    # Restore original geometry and original face rows before embedding UV.
    # Only temporary vertices were split; the asset topology never changes.
    original_mesh = make_mesh(base.surface.mesh.vertices, base.surface.mesh.faces[list(faces)])
    original_local = state_from_corner_uv(original_mesh, local.uv[local.uv_faces], corner_ids=local.uv_faces)
    record["result_seam_edges"] = [list(original_mesh.edges[index]) for index in sorted(original_local.seams)]
    record["result_chart_count"] = int(chart_labels(original_local).max()) + 1
    record["result_corner_uv_ids"] = original_local.uv_faces.tolist()
    if foil_context is not None:
        actual = {original_mesh.edges[i] for i in original_local.seams}
        interior = {original_mesh.edges[i] for i,adj in enumerate(original_mesh.edge_faces) if len(adj)==2}
        locked = foil_region.protected_edges(original_mesh,faces,foil_context.protected)
        missing = set(seams).intersection(interior) - actual
        broken = actual.intersection(locked) - set(seams)
        record["foil_constraints"] = {
            "missing_seams": sorted(missing), "cut_protected_edges": sorted(broken),
            "protected_interior_count": len(locked), "explicit_overrides": sorted(locked.intersection(seams)),
        }
        if missing or broken:
            write_json(output/"reparameterization.json",record)
            return {"status":"REJECTED","execution_success":True,"reason":"FOIL_CONSTRAINT_VIOLATION",
                    "report":str(output/"reparameterization.json")}
    profile = _profile(request)
    from .artist import basic_check
    from .state import Snapshot
    if not np.isfinite(original_local.uv).all():
        record["basic_check"] = {"finite_uv": False}
        write_json(output/"reparameterization.json",record)
        raise ValueError("UNRENDERABLE_UV_REPAIR_NONFINITE_OR_ZERO_AREA")
    local_basic = basic_check(Snapshot(BudgetState(original_local), {}, output, "", snapshot.asset_id))
    if not local_basic["finite_uv"] or local_basic["zero_area_faces"]:
        record["basic_check"] = local_basic
        write_json(output/"reparameterization.json",record)
        raise ValueError("UNRENDERABLE_UV_REPAIR_NONFINITE_OR_ZERO_AREA")
    embedded = embed_region(base,original_local,faces,None)
    proposed = _packed(embedded, profile,deadline=deadline) if pack_after else embedded
    report = geometry_report(proposed,profile) if pack_after else {
        "valid": None, "hard_valid": None, "scope": "global_packing_and_overlap_deferred_not_checked"}
    record["pack_after"] = pack_after
    record["geometry"] = report
    write_json(output/"reparameterization.json",record)
    visual = request.get("acceptance_policy", snapshot.metadata.get("artist_acceptance_policy")) == "visual"
    if visual and basic_check(Snapshot(proposed, {}, output, "", snapshot.asset_id))["zero_area_faces"]:
        raise ValueError("UNRENDERABLE_UV_REPAIR_ZERO_AREA")
    if pack_after and not report["hard_valid"] and not visual:
        return {"status":"REJECTED","execution_success":True,"reason":"REPARAMETERIZATION_GEOMETRY_REJECTED",
                "report":str(output/"reparameterization.json")}
    metadata = _edited_metadata(snapshot,"uv.reparameterize",profile)
    metadata["requires_pack"] = not pack_after
    result = save_snapshot(proposed,output/"snapshot",metadata,snapshot)
    return {**snapshot_result(result),"status":"OK","execution_success":True,
            "geometry_passed":report["valid"],"hard_geometry_passed":report["hard_valid"],"requires_rebake":True,
            "report":str(output/"reparameterization.json"), "requires_pack": not pack_after}
