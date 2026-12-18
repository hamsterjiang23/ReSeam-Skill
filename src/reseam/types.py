"""Explicit original topology and UV-copy state, independent of file importers."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Edge = tuple[int, int]


@dataclass(frozen=True)
class Mesh:
    vertices: FloatArray
    faces: IntArray
    edges: tuple[Edge, ...]
    edge_faces: tuple[tuple[tuple[int, int], ...], ...]
    areas: FloatArray
    scale: float


@dataclass
class MeshState:
    mesh: Mesh
    seams: frozenset[int]
    uv: FloatArray
    uv_faces: IntArray
    version: int = 0
    # Optional explicit shading contract; None preserves the historical flat frame.
    corner_normals: FloatArray | None = None

    def copy(self) -> "MeshState":
        return MeshState(self.mesh, self.seams, self.uv.copy(), self.uv_faces.copy(), self.version,
                         None if self.corner_normals is None else self.corner_normals.copy())
