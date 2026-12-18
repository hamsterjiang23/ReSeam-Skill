"""Full topology and continuous triangle-intersection validation (not raster coverage)."""


import numpy as np

from .mesh import DisjointSet, chart_labels, corner_map
from .types import FloatArray, MeshState


def jacobians(state: MeshState) -> FloatArray:
    triangles = state.mesh.vertices[state.mesh.faces] / state.mesh.scale
    e1, e2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    lengths = np.linalg.norm(e1, axis=1)
    x = np.zeros((len(triangles), 2, 2))
    x[:, 0, 0] = lengths
    x[:, 0, 1] = np.sum(e1 * e2, axis=1) / lengths
    x[:, 1, 1] = np.linalg.norm(np.cross(e1, e2), axis=1) / lengths
    corners = state.uv[state.uv_faces]
    y = np.stack((corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=2)
    return y @ np.linalg.inv(x)


def topology_errors(state: MeshState) -> list[str]:
    errors: list[str] = []
    if state.uv_faces.shape != state.mesh.faces.shape or state.uv.ndim != 2 or state.uv.shape[1] != 2:
        return ["INVALID_UV_SHAPE"]
    if not np.isfinite(state.uv).all() or state.uv_faces.min() < 0 or state.uv_faces.max() >= len(state.uv):
        return ["INVALID_UV_INDEX_OR_COORDINATE"]
    if any(e < 0 or e >= len(state.mesh.edges) or len(state.mesh.edge_faces[e]) != 2 for e in state.seams):
        return ["INVALID_SEAM_ID"]
    expected = corner_map(state.mesh, state.seams).reshape(-1)
    actual = state.uv_faces.reshape(-1)
    forward: dict[int, int] = {}
    inverse: dict[int, int] = {}
    for left, right in zip(expected.tolist(), actual.tolist(), strict=True):
        if forward.setdefault(left, right) != right or inverse.setdefault(right, left) != left:
            return ["UV_COPY_CONNECTIVITY_MISMATCH"]
    for ei in state.seams:
        (a, _), (b, _) = state.mesh.edge_faces[ei]
        same = []
        for vertex in state.mesh.edges[ei]:
            ca = int(np.flatnonzero(state.mesh.faces[a] == vertex)[0])
            cb = int(np.flatnonzero(state.mesh.faces[b] == vertex)[0])
            same.append(state.uv_faces[a, ca] == state.uv_faces[b, cb])
        if all(same):
            errors.append(f"UNREALIZED_SEAM:{ei}")
    labels = chart_labels(state)
    for label in np.unique(labels):
        faces = state.uv_faces[labels == label]
        edges: dict[tuple[int, int], int] = {}
        for face in faces:
            for c in range(3):
                a, b = int(face[c]), int(face[(c + 1) % 3])
                edge = (min(a, b), max(a, b))
                edges[edge] = edges.get(edge, 0) + 1
        boundary = [edge for edge, count in edges.items() if count == 1]
        degree: dict[int, int] = {}
        for a, b in boundary:
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1
        boundary_components = DisjointSet(len(state.uv))
        for a, b in boundary:
            boundary_components.union(a, b)
        loops = len({boundary_components.find(vertex) for vertex in degree})
        chi = len(np.unique(faces)) - len(edges) + len(faces)
        if (
            not boundary
            or chi != 2 - loops
            or any(n != 2 for n in degree.values())
            or any(n > 2 for n in edges.values())
        ):
            errors.append(f"NON_PLANAR_OR_NONMANIFOLD_CHART:{int(label)}")
    return errors


def uv_barycentric(triangle: FloatArray, points: FloatArray) -> FloatArray:
    matrix = np.stack((triangle[1] - triangle[0], triangle[2] - triangle[0]), axis=1)
    coords = np.linalg.solve(matrix, (points - triangle[0]).T).T
    return np.column_stack((1 - coords.sum(axis=1), coords))
