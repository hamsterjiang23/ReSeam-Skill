"""Read the images bound to the GLBs displayed in the workbench."""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
CHANNELS = (
    ("basecolor", "BaseColor", "baseColorTexture"),
    ("normal", "法线", "normalTexture"),
    ("metallic_roughness", "金属度 / 粗糙度", "metallicRoughnessTexture"),
    ("occlusion", "AO", "occlusionTexture"),
    ("emissive", "自发光", "emissiveTexture"),
)


@dataclass(frozen=True)
class PreviewImage:
    mime: str
    length: int
    path: Path | None = None
    offset: int = 0
    data: bytes = b""


def _glb(path: Path) -> tuple[dict[str, object], int, int]:
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("GLB 头部不完整")
        magic, version, total, size, kind = struct.unpack("<4sIII4s", header)
        if (magic != b"glTF" or version != 2 or total != path.stat().st_size
                or kind != b"JSON" or size > min(64 * 1024**2, total - 20)):
            raise ValueError("GLB 头部无效")
        document = json.loads(stream.read(size))
        if not isinstance(document, dict):
            raise TypeError("GLB JSON 无效")
        binary_header = stream.read(8)
        if not binary_header:
            return document, 0, 0
        if len(binary_header) != 8:
            raise ValueError("GLB 数据块不完整")
        count, kind = struct.unpack("<I4s", binary_header)
        if kind != b"BIN\0" or stream.tell() + count > total:
            raise ValueError("GLB 数据块无效")
        return document, stream.tell(), count


def _entry(values: object, index: object) -> dict[str, object]:
    if not isinstance(values, list) or not isinstance(index, int) or not 0 <= index < len(values):
        return {}
    value = values[index]
    return value if isinstance(value, dict) else {}


def _image(job: Path, model: Path, index: int, document: dict[str, object],
           binary_start: int, binary_size: int) -> PreviewImage | None:
    image = _entry(document.get("images"), index)
    uri = image.get("uri")
    if isinstance(uri, str) and uri.startswith("data:"):
        prefix, separator, content = uri[5:].partition(",")
        mime, encoding_separator, encoding = prefix.partition(";")
        if separator and encoding_separator and encoding == "base64" and mime in IMAGE_TYPES.values():
            data = base64.b64decode(content, validate=True)
            if data:
                return PreviewImage(mime, len(data), data=data)
        return None
    if isinstance(uri, str):
        address = urlsplit(uri)
        if address.scheme or address.netloc or address.query or address.fragment:
            return None
        file = (model.parent / unquote(address.path)).resolve()
        mime = IMAGE_TYPES.get(file.suffix.lower())
        if mime and file.is_relative_to(job) and file.is_file():
            return PreviewImage(mime, file.stat().st_size, path=file)
        return None
    view = _entry(document.get("bufferViews"), image.get("bufferView"))
    mime = image.get("mimeType")
    start, length = view.get("byteOffset", 0), view.get("byteLength")
    if (isinstance(mime, str) and mime in IMAGE_TYPES.values() and view.get("buffer") == 0
            and isinstance(start, int) and isinstance(length, int)
            and start >= 0 and length > 0 and start + length <= binary_size):
        return PreviewImage(mime, length, path=model, offset=binary_start + start)
    return None


def material_maps(job: Path, model: Path) -> list[dict[str, object]]:
    document, start, size = _glb(model)
    materials = document.get("materials")
    if not isinstance(materials, list):
        return []
    result = []
    for index in range(len(materials)):
        material = _entry(materials, index)
        pbr = material.get("pbrMetallicRoughness")
        slots = {**material, **(pbr if isinstance(pbr, dict) else {})}
        for channel, label, key in CHANNELS:
            definition = slots.get(key)
            if not isinstance(definition, dict):
                continue
            texture = _entry(document.get("textures"), definition.get("index"))
            extensions = texture.get("extensions")
            if isinstance(extensions, dict) and "KHR_texture_basisu" in extensions:
                continue
            webp = extensions.get("EXT_texture_webp") if isinstance(extensions, dict) else None
            source = webp.get("source") if isinstance(webp, dict) else texture.get("source")
            if isinstance(source, int) and _image(job, model, source, document, start, size):
                result.append({"channel": channel, "label": label, "image": source, "material_index": index,
                               "material": str(material.get("name") or f"材质 {index + 1}")})
    return result


def image_at(job: Path, model: Path, index: int) -> PreviewImage:
    document, start, size = _glb(model)
    image = _image(job, model, index, document, start, size)
    if image is None:
        raise FileNotFoundError("此模型没有可预览的贴图")
    return image
