import json
import struct
from pathlib import Path

import pytest

from reseam.agent_tools.state import write_json
from reseam.workbench import Queue
from reseam.workbench_agent import scope_request, snapshot_receipt
from reseam.workbench_materials import image_at, material_maps


def test_queue_requires_upload_and_preserves_parent_revision(tmp_path: Path) -> None:
    queue = Queue(tmp_path)
    job = queue.create({"model": "asset.obj", "files": ["asset.obj", "albedo.png"], "objective": "保留颜色"})
    with pytest.raises(ValueError, match="未上传"):
        queue.submit(job)
    folder = queue.folder(job)
    (folder / "input/asset.obj").write_bytes(b"model")
    (folder / "input/albedo.png").write_bytes(b"texture")
    queue.submit(job)
    assert queue.summary()[0]["status"] == "queued"
    with queue.connection() as db:
        db.execute("UPDATE revisions SET status='completed' WHERE job=? AND version=1", (job,))
    assert Queue(tmp_path).extend(job, {"parent": 1, "objective": "调整排布"}) == 2
    with pytest.raises(ValueError, match="已有一轮"):
        queue.extend(job, {"parent": 1, "objective": "添加留边"})
    with queue.connection() as db:
        revisions = db.execute("SELECT version, parent, status FROM revisions ORDER BY version").fetchall()
    assert [tuple(row) for row in revisions] == [(1, None, "completed"), (2, 1, "queued")]


def test_scope_request_drops_nested_runtime_overrides(tmp_path: Path) -> None:
    request = {"alternatives": [{"request": {"blender": "outside.exe", "profile": {"gap_pixels": 8}}}]}
    assert scope_request(tmp_path, request) == {"alternatives": [{"request": {"profile": {"gap_pixels": 8}}}]}
    with pytest.raises(ValueError, match="本任务"):
        scope_request(tmp_path, {"before": {"snapshot": str(tmp_path.parent / "other/snapshot.json")}})


def test_snapshot_receipt_excludes_rejected_or_unpublished_candidates(tmp_path: Path) -> None:
    step = tmp_path / "steps/001-uv.pack"
    candidate = step / "snapshot/snapshot.json"
    write_json(step / "result.json", {"status": "REJECTED", "execution_success": True, "snapshot": str(candidate)})
    assert not snapshot_receipt(tmp_path, candidate)
    write_json(step / "result.json", {"status": "OK", "execution_success": True, "snapshot": str(candidate)})
    assert snapshot_receipt(tmp_path, candidate)
    assert not snapshot_receipt(tmp_path, step / "other/snapshot.json")


def test_material_preview_reads_bound_texture_bytes_from_glb(tmp_path: Path) -> None:
    model = tmp_path / "model.glb"
    embedded = b"png bytes"
    document = {
        "asset": {"version": "2.0"},
        "materials": [{"name": "Body", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                       "normalTexture": {"index": 1}}],
        "textures": [{"source": 0}, {"source": 1}],
        "images": [{"mimeType": "image/png", "bufferView": 0}, {"uri": "../other.png"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 4, "byteLength": len(embedded)}],
    }
    data = json.dumps(document).encode()
    data += b" " * (-len(data) % 4)
    binary = b"mesh" + embedded
    binary += b"\0" * (-len(binary) % 4)
    model.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(data) + len(binary), len(data), b"JSON")
                      + data + struct.pack("<I4s", len(binary), b"BIN\0") + binary)

    maps = material_maps(tmp_path, model)
    assert [(item["channel"], item["material"]) for item in maps] == [("basecolor", "Body")]
    image = image_at(tmp_path, model, 0)
    assert image.path == model
    assert model.read_bytes()[image.offset:image.offset + image.length] == embedded
    with pytest.raises(FileNotFoundError):
        image_at(tmp_path, model, 1)
