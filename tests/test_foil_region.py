"""End-to-end regional constraints, exact parent identities and seam planning."""

from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

import numpy as np
import pytest

from reseam.agent_tools.foil_region import ROOT, controls, cuts, distances, local_sd
from reseam.agent_tools.reparameterize import reparameterize
from reseam.agent_tools.state import load_snapshot, read_object, save_snapshot, snapshot_result
from reseam.asset_state import BudgetState
from reseam.mesh import make_mesh, state_from_corner_uv
from reseam.runtime import try_read_runtime
from reseam.types import MeshState
from reseam.workflows.parts import rebuild

BINARY = Path(
    str(try_read_runtime(ROOT).get("foil_regional_binary", ROOT / "native/bin/reseam-foil-regional"))
)
requires_foil = pytest.mark.skipif(
    not BINARY.is_file(), reason="Build the optional Foil regional binary first"
)


def squares() -> MeshState:
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    # Two coincident sheets, interleaved face order, unrelated vertex IDs.
    vertices = np.vstack([points, points])
    faces = np.array([[0, 1, 2], [4, 5, 6], [0, 2, 3], [4, 6, 7]], dtype=np.int64)
    state = state_from_corner_uv(make_mesh(vertices, faces), vertices[faces, :2], corner_ids=faces)
    state.corner_normals = np.tile([0.0, 0.0, 1.0], (*faces.shape, 1))
    return state


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"initial_uv": "existing"}, "GEOMETRY_ONLY"),
        ({"weld_positions": True}, "CANNOT_WELD"),
        ({"foil_strategy": "other"}, "UNKNOWN_FOIL_STRATEGY"),
        ({"face_groups": [1, 1]}, "ORIGINAL_IDS"),
        ({"foil_protected_sets": [[1, 1]]}, "DISJOINT"),
        ({"foil_protected_sets": [[1, 2]]}, "DISJOINT"),
        ({"foil_protected_sets": [[1, True]]}, "DISJOINT"),
        ({"seam_edges": [[0, 2]]}, "OUTSIDE_REGION"),
        ({"seam_edges": [[4, 6], [6, 4]]}, "DUPLICATE"),
    ],
)
def test_bad_regional_request(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        controls(options, (1, 3), squares().mesh)


@requires_foil
@pytest.mark.parametrize(
    ("strategy", "forced"), [("standard", False), ("standard", True), ("part_disk", True)]
)
def test_regional_cuts_and_preservation(tmp_path: Path, strategy: str, forced: bool) -> None:
    original = squares()
    snap = save_snapshot(BudgetState(original), tmp_path / "input", {})
    request = {
        **snapshot_result(snap),
        "backend": "foil",
        "pack_after": False,
        "faces": [3, 1],
        "foil_strategy": strategy,
        "foil_protected_sets": [[1, 3]],
        "seam_edges": [[6, 4]] if forced else [],
    }
    out = tmp_path / "trial"
    result = reparameterize(request, out, monotonic() + 100)
    assert result["status"] == "OK" and result["requires_pack"] and result["requires_rebake"]
    assert result["hard_geometry_passed"] is None
    report = read_object(out / "reparameterization.json")
    assert report["result_seam_edges"] == ([[4, 6]] if forced else [])
    assert report["result_chart_count"] == (2 if forced else 1)
    scores = json.loads((out / "foil/original_edges.json").read_text(encoding="utf8"))
    assert len(scores) == 5
    interior = next(row for row in scores if row["edge"] == [4, 6])
    assert sorted(interior["face_pair"]) == [1, 3]
    assert interior["forced"] == interior["result_seam"] == forced
    assert interior["protected"] != forced
    assert 0 <= interior["visibility"] <= 1 and interior["cost"] > 0
    child = load_snapshot(out / "snapshot").state.surface
    assert np.array_equal(original.mesh.vertices, child.mesh.vertices)
    assert np.array_equal(original.mesh.faces, child.mesh.faces)
    assert original.corner_normals is not None and child.corner_normals is not None
    assert np.array_equal(original.corner_normals, child.corner_normals)
    outside = [0, 2]
    assert np.array_equal(child.uv[child.uv_faces[outside]], original.uv[original.uv_faces[outside]])
    assert load_snapshot(snap.root).state_hash == snap.state_hash


@requires_foil
def test_disconnected_components_keep_parent_ids(tmp_path: Path) -> None:
    snap = save_snapshot(BudgetState(squares()), tmp_path / "input", {})
    request = {
        **snapshot_result(snap),
        "backend": "foil",
        "faces": [0, 1, 2, 3],
        "pack_after": False,
        "seam_edges": [[4, 6]],
        "split_components": True,
        "foil_protected_sets": [[0, 2]],
    }
    out = tmp_path / "trial"
    result = reparameterize(request, out, monotonic() + 100)
    assert result["status"] == "OK"
    report = read_object(out / "reparameterization.json")
    assert report["result_seam_edges"] == [[4, 6]]
    assert report["result_chart_count"] == 3
    assert len(list(out.glob("component_*/foil/original_edges.json"))) == 2


def test_low_cost_path_and_scale_invariance() -> None:
    graph = {0: {1: 8.0, 2: 1.0}, 1: {0: 8.0, 2: 2.0}, 2: {0: 1.0, 1: 2.0}}
    costs, parents = distances(graph, {0})
    assert costs[1] == 3.0 and parents[1] == 2
    plan = {"existing": [[0, 1]], "paths": [{"edges": [[1, 2]]}, {"edges": [[2, 3]]}]}
    assert cuts(plan, 1) == [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="PATH_BUDGET"):
        cuts(plan, 3)
    original = squares()
    initial = local_sd(original, [1, 3])
    original.uv *= 12
    assert np.allclose(initial, 2.0) and np.allclose(initial, local_sd(original, [1, 3]))


@requires_foil
def test_guide_replays_actual_edges_and_binds_paths(tmp_path: Path) -> None:
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.65]])
    tri = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
    surface = state_from_corner_uv(make_mesh(pts, tri), pts[tri, :2], corner_ids=tri)
    snap = save_snapshot(
        BudgetState(surface), tmp_path / "parent", {"parts": [{"id": "cap", "faces": [0, 1, 2, 3]}]}
    )
    for mode in ("actual", "paths"):
        output = tmp_path / mode
        options = {"mode": "actual"} if mode == "actual" else {"mode": "paths", "count": 1}
        result = rebuild(
            {**snapshot_result(snap), "parts": [{"id": "cap", "backend": "foil", "foil_guide": options}]},
            output,
        )
        assert not result["failed_parts"] and result["requires_pack"] and result["visual_accepted"] is False
        source = read_object(output / "part_0_foil/reparameterization.json")
        actual = read_object(output / "part_0/reparameterization.json")
        if mode == "actual":
            assert (
                actual["requested_seam_edges"] == source["result_seam_edges"] == actual["result_seam_edges"]
            )
        else:
            plan = json.loads((output / "part_0_paths.json").read_text(encoding="utf8"))
            assert plan["parent"]["state_hash"] == snap.state_hash
            assert plan["plans"]["foil"]["paths"][0]["tip"] == plan["plans"]["length"]["paths"][0]["tip"] == 4
            assert actual["requested_seam_edges"] == plan["plans"]["foil"]["paths"][0]["edges"]
    with pytest.raises(ValueError, match="CONFLICTING_FOIL_GUIDANCE"):
        rebuild(
            {
                **snapshot_result(snap),
                "parts": [
                    {"id": "cap", "backend": "foil", "foil_guide": {"mode": "actual"}, "seam_edges": [[0, 4]]}
                ],
            },
            tmp_path / "conflict",
        )
