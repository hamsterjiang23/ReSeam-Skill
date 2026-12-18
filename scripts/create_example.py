"""Build Relay, a small original robot with independent UV islands and a directional decal."""

from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

SIZE = 1024
SCALE = 100
PAD = 11
INK = "#122337"
DARK = "#243c50"
SHELL = "#e4eee4"
ORANGE = "#ff7b39"
AQUA = "#6cfaf2"
SILVER = "#87abc0"


@dataclass(frozen=True)
class Part:
    name: str
    center: tuple[float, float, float]
    width: float
    height: float
    depth: float
    radius: float
    front: str
    sides: str


def parts() -> list[Part]:
    body = [
        Part("shell", (0, 0.34, 0), 1.90, 1.36, 0.94, 0.33, SHELL, "#b6d0d3"),
        Part("visor", (0, 0.44, 0.492), 1.65, 0.89, 0.09, 0.26, INK, DARK),
        Part("chassis", (0, -0.60, 0), 1.34, 0.66, 0.78, 0.20, DARK, INK),
        Part("plate", (0, -0.57, 0.41), 1.04, 0.40, 0.08, 0.09, SHELL, SILVER),
        Part("aerial", (0.55, 1.19, -0.12), 0.11, 0.45, 0.11, 0.025, SILVER, DARK),
        Part("beacon", (0.55, 1.45, -0.12), 0.28, 0.23, 0.21, 0.08, AQUA, "#1f989c"),
    ]
    for side in (-1, 1):
        body.extend(
            (
                Part("ear", (side * 1.02, 0.36, -0.03), 0.31, 0.73, 0.56, 0.13, ORANGE, "#d34b22"),
                Part("gauntlet", (side * 0.94, -0.54, 0.03), 0.48, 0.76, 0.69, 0.16, ORANGE, "#c24b24"),
                Part("boot", (side * 0.42, -1.06, 0.08), 0.66, 0.33, 0.92, 0.12, DARK, INK),
            )
        )
    return body


def paint_front(name: str, image: Image.Image, box: tuple[int, int, int, int]) -> None:
    """Paint lamps and one directional badge using only geometric primitives."""
    x, y, w, h = box
    pen = ImageDraw.Draw(image)

    def xy(u: float, v: float) -> tuple[int, int]:
        return round(x + u * w), round(y + v * h)

    def rect(a: float, b: float, c: float, d: float, color: str, r: int = 0) -> None:
        pen.rounded_rectangle((xy(a, b), xy(c, d)), radius=r, fill=color)

    if name == "visor":
        for u in (0.31, 0.69):
            rect(u - 0.078, 0.194, u + 0.078, 0.735, "#174959", 13)
            rect(u - 0.049, 0.25, u + 0.049, 0.66, AQUA, 8)
            rect(u - 0.030, 0.27, u + 0.030, 0.39, "#d5ffef", 4)
        rect(0.463, 0.692, 0.537, 0.74, "#76b6ca", 3)
        rect(0.116, 0.12, 0.358, 0.15, "#41617b", 2)
    elif name == "shell":
        rect(0.366, 0.84, 0.631, 0.895, DARK, 3)
        for i in range(4):
            rect(0.399 + i * 0.06, 0.856, 0.43 + i * 0.06, 0.875, AQUA, 1)
        rect(0.17, 0.839, 0.221, 0.894, ORANGE, 4)
    elif name == "plate":
        rect(0.084, 0.23, 0.32, 0.77, ORANGE, 6)
        pen.polygon([xy(0.138, 0.34), xy(0.138, 0.66), xy(0.26, 0.50)], fill=INK)
        rect(0.41, 0.31, 0.91, 0.455, INK, 2)
        rect(0.41, 0.57, 0.687, 0.68, SILVER, 2)
        rect(0.75, 0.57, 0.91, 0.68, "#15858f", 2)
    elif name in {"ear", "gauntlet"}:
        rect(0.155, 0.175, 0.845, 0.38, "#96391f", 4)
        rect(0.24, 0.229, 0.76, 0.31, "#ffe2a3", 2)
        for v in (0.58, 0.695, 0.81):
            rect(0.29, v, 0.71, v + 0.045, INK, 2)
    elif name == "boot":
        rect(0.2, 0.37, 0.8, 0.63, "#5e8192", 3)
        rect(0.32, 0.435, 0.68, 0.55, AQUA, 1)


def outline(part: Part) -> np.ndarray:
    x, y = part.width * 0.5 - part.radius, part.height * 0.5 - part.radius
    corners = [(x, y), (-x, y), (-x, -y), (x, -y)]
    return np.array(
        [
            (cx + part.radius * math.cos(a), cy + part.radius * math.sin(a))
            for i, (cx, cy) in enumerate(corners)
            for a in np.linspace(i * math.pi / 2, (i + 1) * math.pi / 2, 4)
        ]
    )


def generate(output: Path) -> None:
    image = Image.new("RGBA", (SIZE, SIZE), "#152837")
    vertices: list[list[float]] = []
    texcoords: list[list[float]] = []
    faces: list[list[int]] = []
    # Every face range is an original triangle selection, stable across file reloads.
    metadata: dict[str, list[int]] = {}
    x = y = row = 0

    def tile(w: float, h: float, fill: str, name: str = "", *, reflect: bool = False) -> tuple[int, int]:
        nonlocal x, y, row
        iw, ih = math.ceil(w * SCALE - 1e-9), math.ceil(h * SCALE - 1e-9)
        if x + iw + 2 * PAD > SIZE:
            x, y, row = 0, y + row, 0
        if y + ih + 2 * PAD > SIZE or iw + 2 * PAD > SIZE:
            raise ValueError("Relay atlas is too small")
        ImageDraw.Draw(image).rectangle((x, y, x + iw + 2 * PAD - 1, y + ih + 2 * PAD - 1), fill=fill)
        pos = x + PAD, y + PAD
        if name:
            # Leave the printed detail slightly soft at the smallest scale.
            panel = Image.new("RGBA", (iw + 2 * PAD, ih + 2 * PAD), fill)
            paint_front(name, panel, (PAD, PAD, iw, ih))
            panel = panel.filter(ImageFilter.GaussianBlur(1.15))
            if reflect:
                panel = panel.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image.paste(panel, (x, y))
        x += iw + 2 * PAD
        row = max(row, ih + 2 * PAD)
        return pos

    for part in parts():
        start = len(faces)
        side = "left" if part.center[0] < 0 else "right"
        mirrored = part.center[0] < 0
        points = outline(part)
        size = len(points)

        def add_point(
            xy: np.ndarray, z: float, u: float, v: float, *, mirrored: bool = mirrored, part: Part = part
        ) -> None:
            px = -xy[0] if mirrored else xy[0]
            vertices.append([float(px + part.center[0]), float(xy[1] + part.center[1]), z + part.center[2]])
            texcoords.append([u / SIZE, 1 - v / SIZE])

        def add_faces(*local: tuple[int, int, int], mirrored: bool = mirrored) -> None:
            faces.extend([list(reversed(f)) if mirrored else list(f) for f in local])

        for sign in (1, -1):
            cap = len(vertices)
            tx, ty = tile(
                part.width,
                part.height,
                part.front if sign > 0 else part.sides,
                part.name if sign > 0 else "",
                reflect=mirrored,
            )
            for point in np.vstack(([[0.0, 0.0]], points)):
                u = (-1 if mirrored else 1) * sign * point[0] + part.width / 2
                v = part.height / 2 - point[1]
                add_point(point, sign * part.depth / 2, tx + SCALE * u, ty + SCALE * v)
            for i in range(size):
                a, b = cap + i + 1, cap + (i + 1) % size + 1
                add_faces((cap, a, b) if sign > 0 else (cap, b, a))

        strip = len(vertices)
        walk = np.vstack((points, points[0]))
        length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(walk, axis=0), axis=1))]
        tx, ty = tile(float(length[-1]), part.depth, part.sides)
        for i, (point, t) in enumerate(zip(walk, length, strict=True)):
            u = length[-1] - t if mirrored else t
            for j in (0, 1):
                add_point(point, (j - 0.5) * part.depth, tx + SCALE * u, ty + SCALE * (1 - j) * part.depth)
            if i < size:
                k = strip + 2 * i
                add_faces((k, k + 2, k + 3), (k, k + 3, k + 1))
        key = f"{side}_{part.name}" if part.name in {"ear", "gauntlet", "boot"} else part.name
        metadata[key] = [start, len(faces)]

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = TextureVisuals(
        uv=np.asarray(texcoords),
        material=PBRMaterial(
            name="Relay", baseColorTexture=image, metallicFactor=0.0, roughnessFactor=0.76, alphaMode="OPAQUE"
        ),
    )
    glb = mesh.export(file_type="glb")
    if not isinstance(glb, bytes):
        raise TypeError("GLB export must return binary data")
    n = struct.unpack_from("<I", glb, 12)[0]
    doc = json.loads(glb[20 : 20 + n])
    doc["asset"]["generator"] = "ReSeam Relay"
    doc["extras"] = {"part_face_ranges": metadata, "range_end": "exclusive"}
    data = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()
    data += b" " * (-len(data) % 4)
    payload = struct.pack("<I4s", len(data), b"JSON") + data + glb[20 + n :]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(payload)) + payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    generate(args.output)


if __name__ == "__main__":
    main()
