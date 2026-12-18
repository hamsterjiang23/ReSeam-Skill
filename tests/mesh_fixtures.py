"""Procedural fixtures for normal and projection tests."""
from pathlib import Path

import numpy as np
import trimesh

from reseam.agent_tools.state import Snapshot, save_snapshot
from reseam.asset_state import BudgetState
from reseam.mesh import make_mesh, state_from_corner_uv

BOXES = [([0., 0., 0.], [2., 1., 1.]), ([-.45, .74, 0.], [.16, .48, .16]),
         ([.45, .74, 0.], [.16, .48, .16]), ([0., 1.06, 0.], [1.06, .16, .16])]
BAKE_CONFIG = {"resolution": 128, "gap_pixels": 2., "border_pixels": 2., "padding_pixels": 1.,
               "mip_levels": [0, 1, 2]}


def toolbox(root: Path) -> Snapshot:
    vertices, faces, corners, ids, normals, polygons = [], [], [], [], [], []
    objects: list[dict[str, object]] = []
    for box_id, (center, size) in enumerate(BOXES):
        box = trimesh.creation.box(extents=size)
        xyz, tri = np.asarray(box.vertices) + center, np.asarray(box.faces)
        face_normals = np.asarray(box.face_normals)
        axes = np.argmax(np.abs(face_normals), axis=1)
        groups = axes * 2 + (face_normals[np.arange(12), axes] > 0).astype(int)
        uv = np.empty((12, 3, 2))
        for face, group in enumerate(groups):
            dimensions = [i for i in range(3) if i != axes[face]]
            local = (np.asarray(box.vertices)[tri[face]][:, dimensions] / np.asarray(size)[dimensions] + .5)
            tile = box_id * 6 + int(group)
            uv[face] = local * [.13, .20] + [.025 + (tile % 6) * .16, .025 + (tile // 6) / 4]
        vertices.append(xyz)
        faces.append(tri + box_id * 8)
        corners.append(uv)
        ids.append(tri + (groups[:, None] + box_id * 6) * 8)
        normals.append(np.repeat(face_normals[:, None], 3, axis=1))
        polygons.extend((groups + box_id * 6).tolist())
        objects.append({"node": f"toolbox_{box_id}", "face_start": box_id * 12, "face_count": 12})
    mesh = make_mesh(np.concatenate(vertices), np.concatenate(faces))
    surface = state_from_corner_uv(mesh, np.concatenate(corners), corner_ids=np.concatenate(ids))
    return save_snapshot(BudgetState(surface), root, {"objects": objects,
        "polygon_topology": {"triangle_to_polygon": polygons}, "hard_surface_source": {
            "corner_normals": np.concatenate(normals).tolist(), "sharp_vertex_edges": [],
            "objects": [{**obj, "has_custom_normals": True} for obj in objects]},
        "example": "closed hard box with three-box handle; six charts per cuboid"})


def cylinder(root: Path) -> Snapshot:
    count = 16
    vertices = [[.4*np.cos(2*np.pi*j/count), y, .4*np.sin(2*np.pi*j/count)]
                for y in (-.5, .5) for j in range(count)] + [[0., -.5, 0.], [0., .5, 0.]]
    faces, uv, identities, normals, polygons = [], [], [], [], []
    for j in range(count):
        k = (j+1) % count
        for local, grid in (([j, j+count, k+count], [(j, 0), (j, 1), (j+1, 1)]),
                            ([j, k+count, k], [(j, 0), (j+1, 1), (j+1, 0)])):
            faces.append(local)
            uv.append([[.1+.8*a/count, .1+.5*b] for a, b in grid])
            identities.append([a+b*(count+1) for a, b in grid])
            normals.append([[np.cos(2*np.pi*(v % count)/count), 0., np.sin(2*np.pi*(v % count)/count)]
                            for v in local])
            polygons.append(j)
        for top, local in ((False, [2*count, j, k]), (True, [2*count+1, k+count, j+count])):
            faces.append(local)
            uv.append([[.25+.5*top+vertices[v][0]*.25, .8+vertices[v][2]*.25] for v in local])
            identities.append([100+v+100*top for v in local])
            normals.append([[0., 1. if top else -1., 0.]]*3)
            polygons.append(count+int(top))
    surface = state_from_corner_uv(make_mesh(np.asarray(vertices), np.asarray(faces)), np.asarray(uv),
                                   corner_ids=np.asarray(identities))
    return save_snapshot(BudgetState(surface), root, {"polygon_topology": {"triangle_to_polygon": polygons},
        "hard_surface_source": {"corner_normals": normals, "sharp_vertex_edges": [],
            "objects": [{"face_start": 0, "face_count": len(faces), "has_custom_normals": True}]},
        "example": "smooth evaluated side normals with one longitudinal UV seam; hard cap seams"})
