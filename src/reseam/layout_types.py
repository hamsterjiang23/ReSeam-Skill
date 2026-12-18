"""Face correspondences, reuse groups and similarity transforms."""

from dataclasses import dataclass

SimilarityTransform = tuple[tuple[float, float, float, float],
                            tuple[float, float, float, float], tuple[float, float, float, float]]


@dataclass(frozen=True)
class Correspondence:
    source_face: int
    source_barycentric: tuple[float, float, float]
    target_face: int
    target_barycentric: tuple[float, float, float]
    weight: float


@dataclass(frozen=True)
class ReuseMember:
    """One additional isolated surface, mapped from the group's first member."""

    faces: tuple[int, ...]
    orientation: int
    first_to_member: SimilarityTransform


@dataclass(frozen=True)
class ReuseGroup:
    group_id: str
    first_faces: tuple[int, ...]
    second_faces: tuple[int, ...]
    plane_normal: tuple[float, float, float]
    plane_offset: float
    first_orientation: int = 1
    second_orientation: int = -1
    first_to_second: SimilarityTransform | None = None
    member_maps: tuple[ReuseMember, ...] = ()
