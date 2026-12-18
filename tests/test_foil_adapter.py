"""Fixed-topology and native Foil checks, using only constructed inputs."""

from pathlib import Path

import numpy as np
import pytest

from reseam.agent_tools.state import load_snapshot, read_object, save_snapshot, write_json
from reseam.asset_state import BudgetState
from reseam.backends.foil import NATIVE, foil_config, import_foil
from reseam.backends.runner import run_baseline
from reseam.mesh import make_mesh, read_obj, state_from_corner_uv
from reseam.runtime import linux_path, run_process, try_read_runtime, wsl_command
from reseam.types import Mesh


def _soup(gap: float = 0.0, fin: bool = False) -> Mesh:
    points: list[tuple[float, float, float]] = []
    for row in range(4):
        for column in range(4):
            x = column + (gap if column >= 2 else 0.0)
            a, b = (x, row, 0.0), (x + 1, row, 0.0)
            c, d = (x + 1, row + 1, 0.0), (x, row + 1, 0.0)
            points.extend((a, b, c, a, c, d))
    if fin:
        points.extend(((1.0, 1.0, 0.0), (2.0, 1.0, 0.0), (1.0, 1.0, 1.0)))
    return make_mesh(np.asarray(points, dtype=float), np.arange(len(points)).reshape(-1, 3))


def _pinch() -> Mesh:
    return make_mesh(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=float),
        np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
    )


def _sheets() -> Mesh:
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    return make_mesh(np.vstack((tri, tri)), np.arange(6).reshape(-1, 3))


@pytest.mark.parametrize("request_data", [
    {"weld_positions": "false"}, {"resolution": True}, {"resolution": 0}, {"margin_px": -1},
])
def test_invalid_options(request_data: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError), match="FOIL_"):
        foil_config(request_data)


def test_foil_cannot_replace_parent_geometry_or_omit_corners() -> None:
    mesh = _pinch()
    raw: dict[str, object] = {
        "positions": mesh.vertices.tolist(), "face_positions": mesh.faces[::-1].tolist(),
        "uvs": [[0, 0], [0, 1], [1, 0]], "face_uvs": [[0, 1, 2]],
    }
    with pytest.raises(ValueError, match="FOIL_FACE_CORNER_IDENTITY_CHANGED"):
        import_foil(mesh, raw)
    raw["face_positions"] = mesh.faces.tolist()
    with pytest.raises(ValueError, match="FOIL_INVALID_UV_DATA"):
        import_foil(mesh, raw)
    raw["face_uvs"] = [[0, 1, 2], [-1, 0, 2]]
    with pytest.raises(ValueError, match="FOIL_INVALID_UV_DATA"):
        import_foil(mesh, raw)


RUNTIME = try_read_runtime(NATIVE.parent)
BINARY = Path(str(RUNTIME.get("foil_binary", NATIVE / "bin/reseam-foil")))
requires_foil = pytest.mark.skipif(not BINARY.is_file(), reason="Build native/foil_adapter first")


@requires_foil
@pytest.mark.parametrize(("mesh", "weld", "native_charts", "joins"), [
    pytest.param(_soup(), False, 32, 0, id="soup_no_weld"),
    pytest.param(_soup(), True, 1, 40, id="soup_default"),
    pytest.param(_soup(gap=0.00001), True, 2, 36, id="gap"),
    pytest.param(_soup(fin=True), True, 2, 40, id="three_faces_at_edge"),
    pytest.param(_pinch(), True, 2, 0, id="pinch"),
    pytest.param(_sheets(), True, 2, 0, id="coincident_sheets"),
])
def test_fixed_topology(
    tmp_path: Path, mesh: Mesh, weld: bool, native_charts: int, joins: int,
) -> None:
    import time

    original = state_from_corner_uv(mesh, mesh.vertices[mesh.faces, :2] / 5, corner_ids=mesh.faces)
    original.corner_normals = np.tile([0.0, 0.0, 1.0], (*mesh.faces.shape, 1))
    parent = save_snapshot(BudgetState(original), tmp_path / "parent", {})
    folder = tmp_path / "result"
    folder.mkdir()
    request: dict[str, object] = {
        "method": "foil", "weld_positions": weld, "snapshot": str(parent.root), "state_hash": parent.state_hash,
    }
    write_json(folder / "request.json", request)
    result = run_baseline(request, folder, time.monotonic() + 60)
    assert result["chart_count"] == len(mesh.faces)
    config = result["settings"]
    assert isinstance(config, dict)
    assert config["native_chart_count"] == native_charts
    assert config["new_uv_adjacencies"] == joins
    child = load_snapshot(folder / "snapshot")
    assert not child.state.groups and not child.state.correspondences
    surface = child.state.surface
    np.testing.assert_array_equal(surface.corner_normals, original.corner_normals)
    vertices, faces, uvs, uv_faces = read_obj(folder / "native" / "output.obj")
    np.testing.assert_array_equal(vertices, mesh.vertices)
    np.testing.assert_array_equal(faces, mesh.faces)
    np.testing.assert_array_equal(surface.uv[surface.uv_faces], uvs[uv_faces])
    assert np.isfinite(uvs).all() and uvs.min() >= 0 and uvs.max() <= 1
    assert load_snapshot(parent.root).state_hash == parent.state_hash


@requires_foil
def test_native_nonmanifold(tmp_path: Path) -> None:
    # ReSeam rejects raw three-face edges before baseline dispatch. Test the Rust adapter independently.
    obj = tmp_path / "input.obj"
    obj.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 -1 0\nv 0 0 1\nf 1 2 3\nf 2 1 4\nf 1 2 5\n",
        encoding="ascii",
    )
    vertices, faces, _, _ = read_obj(obj)
    with pytest.raises(ValueError, match="Nonmanifold"):
        make_mesh(vertices, faces)
    cfg = tmp_path / "config.json"
    write_json(cfg, foil_config({}))
    args = [linux_path(x) for x in (BINARY, obj, cfg, tmp_path)]
    run_process(wsl_command(RUNTIME, args, 60), tmp_path, 60)
    raw = read_object(tmp_path / "raw.json")
    np.testing.assert_array_equal(raw["face_positions"], faces)
    assert read_object(tmp_path / "stats.json")["chart_count"] == 2
