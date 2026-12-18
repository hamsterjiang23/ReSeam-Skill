"""Automatic anomaly clustering and occlusion-aware 3D + UV closeup diagnostics for VLM Agents."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from ..mesh import DisjointSet, chart_labels
from ..texture import encode_rgba8, load_reference, sample_rgba8
from ..types import FloatArray, IntArray, Mesh
from ..validation import jacobians
from .state import Snapshot, check_deadline, read_object, require_snapshot, write_json


def _direction_to_angles(vec: FloatArray) -> tuple[float, float]:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return 25.0, 20.0
    d = vec / norm
    elevation = float(np.degrees(np.arcsin(np.clip(d[1], -1.0, 1.0))))
    azimuth = float(np.degrees(np.arctan2(d[0], d[2])))
    return azimuth, elevation


def _rasterize_focused(
    mesh: Mesh,
    focus_faces: IntArray,
    size: int,
    azimuth: float,
    elevation: float,
    margin_scale: float,
    deadline: float,
) -> tuple[IntArray, FloatArray, FloatArray]:
    """Orthographic z-buffer rasterization framed tightly around focus_faces with surrounding context."""
    azimuth_r, elevation_r = np.radians([azimuth, elevation])
    direction = np.asarray(
        [
            math.sin(azimuth_r) * math.cos(elevation_r),
            math.sin(elevation_r),
            math.cos(azimuth_r) * math.cos(elevation_r),
        ],
        dtype=float,
    )
    right = np.asarray([math.cos(azimuth_r), 0.0, -math.sin(azimuth_r)], dtype=float)
    up = np.cross(direction, right)
    projection = np.column_stack((mesh.vertices @ right, mesh.vertices @ up))

    focus_verts = np.unique(mesh.faces[focus_faces])
    focus_proj = projection[focus_verts]
    fmin = focus_proj.min(axis=0)
    fmax = focus_proj.max(axis=0)
    center = (fmin + fmax) * 0.5
    full_extent = max(float(np.ptp(projection, axis=0).max()), 1e-12)
    raw_extent = float(np.max(fmax - fmin))
    extent = max(raw_extent * margin_scale, full_extent * 0.12, 1e-12)
    extent = min(extent, full_extent * 1.05)

    screen = (projection - center) / extent * (size - 8)
    screen[:, 1] *= -1.0
    screen += size * 0.5
    depth = mesh.vertices @ direction

    face_image = np.full((size, size), -1, dtype=np.int64)
    bary_image = np.zeros((size, size, 3), dtype=np.float64)
    zbuffer = np.full((size, size), -np.inf, dtype=np.float64)
    depth_tolerance = max(float(np.ptp(depth)), 1.0) * 1e-12

    for face_id, face in enumerate(mesh.faces):
        if face_id % 512 == 0:
            check_deadline(deadline)
        triangle = screen[face]
        low_x = math.floor(float(triangle[:, 0].min()) - 0.5)
        high_x = math.ceil(float(triangle[:, 0].max()) - 0.5)
        low_y = math.floor(float(triangle[:, 1].min()) - 0.5)
        high_y = math.ceil(float(triangle[:, 1].max()) - 0.5)
        if high_x < 0 or low_x >= size or high_y < 0 or low_y >= size:
            continue
        low_x = max(0, low_x)
        low_y = max(0, low_y)
        high_x = min(size - 1, high_x)
        high_y = min(size - 1, high_y)
        matrix = np.column_stack((triangle[1] - triangle[0], triangle[2] - triangle[0]))
        if abs(float(np.linalg.det(matrix))) < 1e-14:
            continue
        xx, yy = np.meshgrid(np.arange(low_x, high_x + 1), np.arange(low_y, high_y + 1))
        x, y = xx.reshape(-1), yy.reshape(-1)
        points = np.column_stack((x + 0.5, y + 0.5))
        tail = np.linalg.solve(matrix, (points - triangle[0]).T).T
        bary = np.column_stack((1.0 - tail.sum(axis=1), tail))
        inside = np.all(bary >= -1e-10, axis=1)
        interpolated = bary @ depth[face]
        visible = inside & (interpolated > zbuffer[y, x] + depth_tolerance)
        x, y = x[visible], y[visible]
        face_image[y, x] = face_id
        bary_image[y, x] = bary[visible]
        zbuffer[y, x] = interpolated[visible]
    return face_image, bary_image, zbuffer


def _collect_anomalies(
    snapshot: Snapshot,
    request: dict[str, object],
    anisotropy_threshold: float,
    density_ratio_threshold: float,
) -> tuple[dict[int, list[str]], FloatArray, FloatArray]:
    """Identify anomalous faces with reason tags and per-face severity metrics."""
    surface = snapshot.state.surface
    mesh = surface.mesh
    face_count = len(mesh.faces)
    jac = jacobians(surface)
    det = np.linalg.det(jac)
    svals = np.linalg.svd(jac, compute_uv=False)
    smax = svals[:, 0]
    smin = np.maximum(svals[:, 1], 1e-18)
    anisotropy = np.where(np.isfinite(smax / smin), smax / smin, 1e9)
    areas_uv = np.abs(det)
    positive_uv = areas_uv[areas_uv > 1e-16]
    median_density = float(np.median(np.sqrt(positive_uv))) if len(positive_uv) else 1.0
    face_density = np.sqrt(np.maximum(areas_uv, 0.0))

    labels = chart_labels(surface)
    chart_dominant_sign: dict[int, int] = {}
    for cid in np.unique(labels):
        idx = np.flatnonzero(labels == cid)
        pos_area = float(mesh.areas[idx][det[idx] > 1e-16].sum())
        neg_area = float(mesh.areas[idx][det[idx] < -1e-16].sum())
        chart_dominant_sign[int(cid)] = 1 if pos_area >= neg_area else -1

    reasons: dict[int, list[str]] = defaultdict(list)

    explicit = request.get("faces")
    if explicit is not None:
        if not isinstance(explicit, list) or any(
            type(f) is not int or not 0 <= f < face_count for f in explicit
        ):
            raise ValueError("ANOMALY_EXPLICIT_FACES_INVALID")
        for f in explicit:
            reasons[int(f)].append("EXPLICIT_FOCUS")
    else:
        for f in range(face_count):
            if not np.isfinite(det[f]) or abs(float(det[f])) <= 1e-16:
                reasons[f].append("ZERO_OR_NONFINITE_UV_AREA")
                continue
            sign = 1 if det[f] >= 0 else -1
            if sign != chart_dominant_sign[int(labels[f])]:
                reasons[f].append("FLIPPED_IN_CHART")
            if float(anisotropy[f]) > anisotropy_threshold:
                reasons[f].append("HIGH_ANISOTROPY")
            if median_density > 1e-12:
                ratio = max(float(face_density[f]) / median_density, median_density / max(float(face_density[f]), 1e-18))
                if ratio > density_ratio_threshold:
                    reasons[f].append("EXTREME_TEXEL_DENSITY")

        # Optionally merge flagged faces from external inspect / validate / preflight JSON reports.
        for key, tag in (
            ("inspection_json", "INSPECTION_FLAGGED"),
            ("validation_json", "VALIDATION_FLAGGED"),
            ("preflight_json", "PREFLIGHT_FLAGGED"),
        ):
            raw_path = request.get(key)
            if isinstance(raw_path, str) and raw_path.strip():
                data = read_object(Path(raw_path))
                for face_id in _extract_reported_faces(data, face_count):
                    if tag not in reasons[face_id]:
                        reasons[face_id].append(tag)

    return reasons, anisotropy, det


def _extract_reported_faces(data: object, face_count: int) -> set[int]:
    """Extract original face IDs from known failure/exceedance fields in diagnostic JSON reports."""
    found: set[int] = set()
    target_keys = {
        "overlap_faces",
        "exceedance_faces",
        "zero_area_faces",
        "flipped_faces",
        "failed_faces",
        "invalid_faces",
        "bad_faces",
    }

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in target_keys and isinstance(v, list):
                    for item in v:
                        if type(item) is int and 0 <= item < face_count:
                            found.add(item)
                else:
                    walk(v)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    walk(item)

    walk(data)
    return found


def _cluster_faces(mesh: Mesh, anomalous_ids: list[int]) -> list[list[int]]:
    if not anomalous_ids:
        return []
    dsu = DisjointSet(len(anomalous_ids))
    edge_owners: dict[tuple[int, int], int] = {}
    for idx, face_id in enumerate(anomalous_ids):
        tri = mesh.faces[face_id]
        for corner in range(3):
            u, v = int(tri[corner]), int(tri[(corner + 1) % 3])
            edge = (u, v) if u < v else (v, u)
            prev = edge_owners.get(edge)
            if prev is None:
                edge_owners[edge] = idx
            else:
                dsu.union(prev, idx)
    grouped: dict[int, list[int]] = defaultdict(list)
    for idx, face_id in enumerate(anomalous_ids):
        grouped[dsu.find(idx)].append(face_id)
    return list(grouped.values())


def _recommend_action(cluster_reasons: set[str]) -> str:
    if "ZERO_OR_NONFINITE_UV_AREA" in cluster_reasons:
        return "Re-import with repair_degenerate_faces=true or locally reparameterize with an explicit seam cut."
    if "FLIPPED_IN_CHART" in cluster_reasons:
        return "Add an opening seam around the folded patch and re-run uv.reparameterize (blender_minimum_stretch or optcuts)."
    if "HIGH_ANISOTROPY" in cluster_reasons or "EXTREME_TEXEL_DENSITY" in cluster_reasons:
        return "Add a local stress-relief seam along the crease/backside and re-unwrap this region (or use artist.relax)."
    if "PREFLIGHT_FLAGGED" in cluster_reasons or "VALIDATION_FLAGGED" in cluster_reasons:
        return "Inspect local normal/projection alignment or split the island along sharp feature edges."
    return "Inspect the highlighted 3D and UV closeups and adjust local seams or protection boundaries."


def _render_uv_zoom(
    snapshot: Snapshot,
    cluster_faces: set[int],
    size: int,
) -> tuple[Image.Image, list[list[float]]]:
    """Render zoomed UV panel centered on cluster_faces with neighboring island context."""
    surface = snapshot.state.surface
    corners = surface.uv[surface.uv_faces]
    cluster_ids = np.asarray(sorted(cluster_faces), dtype=np.int64)
    c_uv = corners[cluster_ids].reshape(-1, 2)
    finite = c_uv[np.all(np.isfinite(c_uv), axis=1)]
    if not len(finite):
        finite = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=float)
    uv_min = finite.min(axis=0)
    uv_max = finite.max(axis=0)
    center = (uv_min + uv_max) * 0.5
    span = max(float(np.max(uv_max - uv_min)) * 2.2, 0.08)
    half = span * 0.5
    lo = center - half
    hi = center + half

    canvas = Image.new("RGB", (size, size), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)

    def to_px(pts: FloatArray) -> list[tuple[float, float]]:
        nx = (pts[:, 0] - lo[0]) / max(span, 1e-12) * (size - 24) + 12.0
        ny = (1.0 - (pts[:, 1] - lo[1]) / max(span, 1e-12)) * (size - 24) + 12.0
        return [(float(x), float(y)) for x, y in zip(nx, ny, strict=True)]

    # Draw context triangles whose bbox intersects the zoom window, then anomalous faces on top.
    fmins = corners.min(axis=1)
    fmaxs = corners.max(axis=1)
    in_window = np.flatnonzero(
        (fmaxs[:, 0] >= lo[0]) & (fmins[:, 0] <= hi[0]) & (fmaxs[:, 1] >= lo[1]) & (fmins[:, 1] <= hi[1])
    )
    for f in in_window:
        if int(f) in cluster_faces:
            continue
        pts = corners[int(f)]
        if not np.isfinite(pts).all():
            continue
        draw.polygon(to_px(pts), fill=(215, 224, 236), outline=(140, 152, 168))
    for f in cluster_ids:
        pts = corners[int(f)]
        if not np.isfinite(pts).all():
            continue
        draw.polygon(to_px(pts), fill=(232, 72, 72), outline=(120, 18, 18))

    # Draw [0, 1]^2 unit square reference frame if visible in window.
    box_pts = to_px(np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]], dtype=float))
    draw.line(box_pts, fill=(40, 110, 210), width=2)
    return canvas, [uv_min.tolist(), uv_max.tolist()]


def _draw_banner(image: Image.Image, text: str) -> Image.Image:
    banner_h = 28
    out = Image.new("RGB", (image.width, image.height + banner_h), (24, 28, 36))
    out.paste(image, (0, banner_h))
    draw = ImageDraw.Draw(out)
    draw.text((10, 7), text, fill=(242, 245, 250))
    return out


def render_anomaly_closeups(request: dict[str, object], output: Path, deadline: float) -> dict[str, object]:
    """Cluster anomalous faces and generate occlusion-aware 3D + UV closeup comparison sheets."""
    check_deadline(deadline)
    snapshot = require_snapshot(request)
    surface = snapshot.state.surface
    mesh = surface.mesh

    size = request.get("size", 384)
    if type(size) is not int or not 128 <= size <= 1024:
        raise ValueError("CLOSEUP_SIZE_MUST_BE_128_TO_1024")
    max_clusters = request.get("max_clusters", 4)
    if type(max_clusters) is not int or not 1 <= max_clusters <= 12:
        raise ValueError("MAX_CLUSTERS_MUST_BE_1_TO_12")
    anisotropy_threshold = float(str(request.get("anisotropy_threshold", 3.0)))
    density_ratio_threshold = float(str(request.get("density_ratio_threshold", 4.0)))
    if not math.isfinite(anisotropy_threshold) or anisotropy_threshold <= 1.0:
        raise ValueError("ANISOTROPY_THRESHOLD_MUST_BE_GT_1")
    if not math.isfinite(density_ratio_threshold) or density_ratio_threshold <= 1.0:
        raise ValueError("DENSITY_RATIO_THRESHOLD_MUST_BE_GT_1")

    reasons_map, anisotropy, det = _collect_anomalies(
        snapshot, request, anisotropy_threshold, density_ratio_threshold
    )
    anomalous_ids = sorted(reasons_map)
    clusters_raw = _cluster_faces(mesh, anomalous_ids)
    total_area = max(float(mesh.areas.sum()), 1e-18)

    # Optional BaseColor reference for 3-panel closeup when available.
    source_tex: tuple[NDArray[np.uint8], FloatArray, FloatArray, bool] | None = None
    ref_path = snapshot.metadata.get("reference_glb")
    if isinstance(ref_path, str) and Path(ref_path).is_file():
        try:
            ref = load_reference(Path(ref_path))
            if len(ref.faces) == len(mesh.faces) and np.allclose(
                ref.vertices[ref.faces], mesh.vertices[mesh.faces], rtol=1e-4, atol=mesh.scale * 1e-4
            ):
                source_tex = (ref.image, ref.corner_uv, ref.base_factor, ref.repeat)
        except Exception:  # noqa: BLE001 -- diagnostic closeup falls back cleanly to checker-only view
            source_tex = None

    def cluster_score(face_ids: list[int]) -> float:
        idx = np.asarray(face_ids, dtype=np.int64)
        area = float(mesh.areas[idx].sum())
        max_aniso = min(float(np.max(anisotropy[idx])), 500.0)
        has_hard = any(
            tag in {"ZERO_OR_NONFINITE_UV_AREA", "FLIPPED_IN_CHART", "INSPECTION_FLAGGED"}
            for f in face_ids
            for tag in reasons_map[f]
        )
        return (10.0 if has_hard else 1.0) * (1.0 + math.log1p(max_aniso)) * (area / total_area + 1e-4)

    clusters_raw.sort(key=cluster_score, reverse=True)
    selected_clusters = clusters_raw[:max_clusters]

    tris = mesh.vertices[mesh.faces]
    face_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
    unit_normals = np.divide(face_normals, np.maximum(norms, 1e-18))

    output.mkdir(parents=True, exist_ok=True)
    cluster_records: list[dict[str, object]] = []
    cards: list[Image.Image] = []

    for cluster_idx, face_ids in enumerate(selected_clusters, 1):
        check_deadline(deadline)
        idx = np.asarray(face_ids, dtype=np.int64)
        face_set = set(face_ids)
        mean_normal = (unit_normals[idx] * mesh.areas[idx][:, None]).sum(axis=0)
        base_az, base_el = _direction_to_angles(mean_normal)
        candidate_angles = [
            (base_az, base_el),
            (base_az + 35.0, float(np.clip(base_el + 15.0, -85.0, 85.0))),
            (base_az - 35.0, float(np.clip(base_el + 15.0, -85.0, 85.0))),
            (base_az + 35.0, float(np.clip(base_el - 20.0, -85.0, 85.0))),
            (base_az + 180.0, float(np.clip(-base_el, -85.0, 85.0))),
        ]
        # Probe visibility at low res first to pick the least occluded view quickly.
        best_angle = candidate_angles[0]
        best_hits = -1
        for az, el in candidate_angles:
            probe_ids, _, _ = _rasterize_focused(mesh, idx, 96, az, el, 1.8, deadline)
            hits = int(np.isin(probe_ids, idx).sum())
            if hits > best_hits:
                best_hits = hits
                best_angle = (az, el)

        face_img, bary_img, _ = _rasterize_focused(mesh, idx, size, best_angle[0], best_angle[1], 1.9, deadline)
        visible = face_img >= 0
        vis_faces = face_img[visible]
        is_target_px = np.isin(face_img, idx)

        # Panel 1: 3D Checker with red tint overlay on anomalous faces.
        checker_px = np.full((size, size, 3), (242, 245, 250), dtype=np.uint8)
        if np.any(visible):
            uv = np.einsum("nk,nkj->nj", bary_img[visible], surface.uv[surface.uv_faces[vis_faces]])
            finite_uv = np.all(np.isfinite(uv), axis=1)
            safe_uv = np.where(finite_uv[:, None], uv, 0.0)
            checks = (np.floor(safe_uv * 24.0).astype(np.int64).sum(axis=1) % 2).astype(bool)
            base_rgb = np.where(checks[:, None], [52, 68, 92], [232, 236, 242]).astype(np.uint8)
            checker_px[visible] = base_rgb
            target_mask = is_target_px
            if np.any(target_mask):
                blended = checker_px[target_mask].astype(float) * 0.45 + np.asarray([235.0, 48.0, 48.0]) * 0.55
                checker_px[target_mask] = np.clip(blended, 0, 255).astype(np.uint8)
        panel_3d = Image.fromarray(checker_px)

        # Panel 2 (optional): BaseColor closeup if matched reference texture exists.
        panels = [_draw_banner(panel_3d, f"C{cluster_idx} 3D Checker + Anomaly (red)")]
        if source_tex is not None:
            tex_img, corner_uv, factor, repeat = source_tex
            color_px = np.full((size, size, 3), (242, 245, 250), dtype=np.uint8)
            if np.any(visible):
                src_uv = np.einsum("nk,nkj->nj", bary_img[visible], corner_uv[vis_faces])
                rgba = sample_rgba8(tex_img, src_uv, repeat=repeat) * factor
                color_px[visible] = encode_rgba8(rgba)[:, :3]
            panels.append(_draw_banner(Image.fromarray(color_px), f"C{cluster_idx} Source BaseColor"))

        # Panel 3: Zoomed UV panel.
        uv_panel, uv_bounds = _render_uv_zoom(snapshot, face_set, size)
        panels.append(_draw_banner(uv_panel, f"C{cluster_idx} UV Zoom (red=anomaly)"))

        card = Image.new("RGB", (sum(p.width for p in panels), panels[0].height), (255, 255, 255))
        cursor = 0
        for p in panels:
            card.paste(p, (cursor, 0))
            cursor += p.width
        card_path = output / f"closeup_cluster_{cluster_idx}.png"
        card.save(card_path)
        cards.append(card)

        cluster_reason_set = {tag for f in face_ids for tag in reasons_map[f]}
        cluster_records.append({
            "cluster_id": cluster_idx,
            "face_count": len(face_ids),
            "area_fraction": float(mesh.areas[idx].sum()) / total_area,
            "reasons": sorted(cluster_reason_set),
            "max_anisotropy": float(np.max(anisotropy[idx])),
            "min_abs_det": float(np.min(np.abs(det[idx]))),
            "camera": {"azimuth": round(best_angle[0], 2), "elevation": round(best_angle[1], 2)},
            "visible_pixels": int(is_target_px.sum()),
            "uv_bounds": uv_bounds,
            "closeup_image": str(card_path.resolve()),
            "recommended_action": _recommend_action(cluster_reason_set),
            "sample_faces": face_ids[:24],
            "faces": face_ids,
        })

    overview_path: str | None = None
    if cards:
        overview = Image.new(
            "RGB",
            (max(c.width for c in cards), sum(c.height for c in cards)),
            (255, 255, 255),
        )
        y_cursor = 0
        for c in cards:
            overview.paste(c, (0, y_cursor))
            y_cursor += c.height
        ov_file = output / "anomalies_overview.png"
        overview.save(ov_file)
        overview_path = str(ov_file.resolve())

    report: dict[str, object] = {
        "state_hash": snapshot.state_hash,
        "asset_id": snapshot.asset_id,
        "anisotropy_threshold": anisotropy_threshold,
        "density_ratio_threshold": density_ratio_threshold,
        "total_anomalous_faces": len(anomalous_ids),
        "total_cluster_count": len(clusters_raw),
        "rendered_cluster_count": len(cluster_records),
        "overview_image": overview_path,
        "clusters": cluster_records,
        "quality_evidence": False,
        "note": "Diagnostic anomaly closeups for visual localization; not quality acceptance.",
    }
    write_json(output / "anomaly_closeups.json", report)

    compact_clusters = [
        {k: v for k, v in item.items() if k != "faces"} for item in cluster_records
    ]
    return {
        "status": "OK",
        "execution_success": True,
        "state_hash": snapshot.state_hash,
        "asset_id": snapshot.asset_id,
        "total_anomalous_faces": len(anomalous_ids),
        "total_cluster_count": len(clusters_raw),
        "rendered_cluster_count": len(cluster_records),
        "overview_image": overview_path,
        "clusters": compact_clusters,
        "report": str((output / "anomaly_closeups.json").resolve()),
    }
