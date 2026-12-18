"""Local HTTP workbench and persistent, single-worker job queue."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from .workbench_agent import execute_revision
from .workbench_materials import PreviewImage, image_at, material_maps

STATIC = Path(__file__).with_name("workbench_ui")
ID = re.compile(r"[0-9a-f]{32}")
TERMINAL = {"completed", "failed", "interrupted"}
MIME = {
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".glb": "model/gltf-binary",
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".md": "text/plain; charset=utf-8",
    ".json": "application/json; charset=utf-8", ".zip": "application/zip",
}
UPLOAD_LIMIT = 2 * 1024**3


def filename(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > 200:
        raise ValueError("文件名为空或太长")
    if value != value.strip(" .") or re.search(r'[\\/:*?"<>|\x00-\x1f]', value) or Path(value).is_reserved():
        raise ValueError("文件名包含不可用字符")
    return value


def objective(value: object) -> str:
    if not isinstance(value, str) or len(value.strip()) > 4000:
        raise ValueError("整理要求最多 4,000 个字符")
    return value.strip()


class Queue:
    def __init__(self, data: Path) -> None:
        self.data = data
        self.db = data / "tasks.sqlite3"
        self.changed = threading.Event()
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, model TEXT NOT NULL, files TEXT NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS revisions (
                    job TEXT NOT NULL REFERENCES jobs(id), version INTEGER NOT NULL, parent INTEGER,
                    objective TEXT NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT,
                    PRIMARY KEY (job, version)
                );
                UPDATE revisions SET status='interrupted', error='服务中断。可从该版本继续整理。'
                WHERE status='running';
            """)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.db, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    def folder(self, job: str) -> Path:
        if not ID.fullmatch(job):
            raise FileNotFoundError("找不到任务")
        return self.data / job

    def get(self, db: sqlite3.Connection, job: str) -> sqlite3.Row:
        self.folder(job)
        entry = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
        if entry is None:
            raise FileNotFoundError("找不到任务")
        return entry

    def create(self, body: dict[str, object]) -> str:
        model = filename(body.get("model"))
        files = body.get("files")
        if not isinstance(files, list) or not 1 <= len(files) <= 100:
            raise ValueError("请选择模型，最多上传 100 个文件")
        names = [filename(name) for name in files]
        if model not in names or len({name.casefold() for name in names}) != len(names):
            raise ValueError("请指定主模型并检查文件重名")
        instruction = objective(body.get("objective", ""))
        job = uuid.uuid4().hex
        (self.folder(job) / "input").mkdir(parents=True)
        with self.connection() as db:
            db.execute("INSERT INTO jobs VALUES (?, ?, ?, ?)", (job, model, json.dumps(names), time.time()))
            db.execute("INSERT INTO revisions VALUES (?, 1, NULL, ?, 'uploading', NULL, NULL)", (job, instruction))
        return job

    def submit(self, job: str) -> None:
        with self.connection() as db:
            entry = self.get(db, job)
            inputs = self.folder(job) / "input"
            if any(not (inputs / name).is_file() for name in json.loads(entry["files"])):
                raise ValueError("仍有文件未上传")
            db.execute("UPDATE revisions SET status='queued' WHERE job=? AND status='uploading'", (job,))
        self.changed.set()

    def extend(self, job: str, body: dict[str, object]) -> int:
        parent = body.get("parent")
        instruction = objective(body.get("objective"))
        if type(parent) is not int or not instruction:
            raise ValueError("请选择结果版本并填写追加要求")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.get(db, job)
            prior = db.execute("SELECT status FROM revisions WHERE job=? AND version=?", (job, parent)).fetchone()
            if prior is None or prior["status"] not in TERMINAL:
                raise ValueError("请等待该版本完成")
            if db.execute("SELECT 1 FROM revisions WHERE job=? AND status IN ('queued','running')",
                          (job,)).fetchone():
                raise ValueError("该任务已有一轮正在处理")
            version = db.execute("SELECT MAX(version)+1 FROM revisions WHERE job=?", (job,)).fetchone()[0]
            db.execute("INSERT INTO revisions VALUES (?, ?, ?, ?, 'queued', NULL, NULL)",
                       (job, version, parent, instruction))
        self.changed.set()
        return int(version)

    def summary(self) -> list[dict[str, object]]:
        with self.connection() as db:
            return [dict(row) for row in db.execute("""
                SELECT jobs.id, jobs.model, jobs.created, r.version, r.status
                FROM jobs JOIN revisions r ON r.job=jobs.id
                WHERE r.version=(SELECT MAX(version) FROM revisions WHERE job=jobs.id)
                ORDER BY jobs.created DESC
            """)]

    def details(self, job: str) -> dict[str, object]:
        with self.connection() as db:
            entry = dict(self.get(db, job))
            revisions = [dict(row) for row in db.execute(
                "SELECT * FROM revisions WHERE job=? ORDER BY version", (job,))]
        for revision in revisions:
            if revision["result"]:
                revision["result"] = json.loads(revision["result"])
            trace = self.folder(job) / f"v{revision['version']}" / "events.jsonl"
            events = []
            if trace.is_file():
                for line in trace.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            revision["events"] = events
        return {**entry, "files": json.loads(entry["files"]), "revisions": revisions}

    def preview_models(self, job: str, version: int) -> tuple[Path, Path]:
        base = self.folder(job).resolve()
        with self.connection() as db:
            result = db.execute("SELECT result FROM revisions WHERE job=? AND version=? AND status='completed'",
                                (job, version)).fetchone()
        if result is None or not result["result"]:
            raise FileNotFoundError("该版本暂无最终预览")
        before, after = ((base / name).resolve() for name in json.loads(result["result"])["models"])
        if any(not path.is_relative_to(base) or path.suffix.lower() != ".glb" for path in (before, after)):
            raise ValueError("预览模型路径无效")
        return before, after

    def work(self, root: Path, codex: Path) -> None:
        while True:
            self.changed.clear()
            with self.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("""
                    SELECT revisions.*, jobs.model, jobs.files FROM revisions JOIN jobs ON jobs.id=revisions.job
                    WHERE revisions.status='queued' ORDER BY jobs.created, revisions.version LIMIT 1
                """).fetchone()
                if row is not None:
                    db.execute("UPDATE revisions SET status='running' WHERE job=? AND version=?",
                               (row["job"], row["version"]))
            if row is None:
                self.changed.wait(2)
                continue
            result = None
            try:
                result = execute_revision(root, codex, self.folder(row["job"]), row["model"],
                                          row["version"], row["parent"], row["objective"])
                status, error = "completed", None
            except Exception as failure:  # noqa: BLE001 -- persist every revision failure at the queue boundary
                status, error = "failed", str(failure)[:2000]
            with self.connection() as db:
                db.execute("UPDATE revisions SET status=?, result=?, error=? WHERE job=? AND version=?",
                           (status, json.dumps(result, ensure_ascii=False) if result else None,
                            error, row["job"], row["version"]))


class WorkbenchServer(ThreadingHTTPServer):
    def __init__(self, port: int, queue: Queue) -> None:
        self.queue = queue
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    server: WorkbenchServer

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        if str(code).startswith(("4", "5")):
            super().log_request(code, size)

    def segments(self) -> list[str]:
        port = self.server.server_port
        host = self.headers.get("Host")
        allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if host not in allowed_hosts or (origin and origin != f"http://{host}"):
            raise PermissionError("此工作台只接受同源本机请求")
        return [unquote(part) for part in urlsplit(self.path).path.strip("/").split("/")]

    def respond(self, status: int, value: object) -> None:
        payload = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", MIME[".json"])
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def length(self, limit: int) -> int:
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= limit:
            raise ValueError("请求为空或超过文件大小限制")
        return length

    def body(self) -> dict[str, object]:
        if self.headers.get_content_type() != "application/json":
            raise ValueError("需要 JSON 请求")
        value = json.loads(self.rfile.read(self.length(64 * 1024)))
        if not isinstance(value, dict):
            raise TypeError("需要 JSON 对象")
        return value

    def send_file(self, file: Path, download: bool = False) -> None:
        with file.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            self.send_response(200)
            self.send_header("Content-Type", MIME.get(file.suffix.lower(), "application/octet-stream"))
            self.send_header("Content-Length", str(size))
            self.send_header("X-Content-Type-Options", "nosniff")
            if download:
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(file.name)}")
            self.end_headers()
            shutil.copyfileobj(stream, self.wfile)

    def send_texture(self, texture: PreviewImage) -> None:
        self.send_response(200)
        self.send_header("Content-Type", texture.mime)
        self.send_header("Content-Length", str(texture.length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if texture.path is None:
            self.wfile.write(texture.data)
            return
        with texture.path.open("rb") as stream:
            stream.seek(texture.offset)
            remaining = texture.length
            while remaining and (block := stream.read(min(remaining, 1024**2))):
                self.wfile.write(block)
                remaining -= len(block)

    def do_GET(self) -> None:
        try:
            parts = self.segments()
            queue = self.server.queue
            match parts:
                case [""]:
                    self.send_file(STATIC / "index.html")
                case ["app.css" | "app.js" as file]:
                    self.send_file(STATIC / file)
                case ["model-viewer.min.js"]:
                    self.send_file(STATIC / "node_modules/@google/model-viewer/dist/model-viewer.min.js")
                case ["api", "jobs"]:
                    self.respond(200, queue.summary())
                case ["api", "jobs", job]:
                    self.respond(200, queue.details(job))
                case ["api", "jobs", job, "materials", version]:
                    before, after = queue.preview_models(job, int(version))
                    base = queue.folder(job)
                    self.respond(200, [material_maps(base, before), material_maps(base, after)])
                case ["api", "jobs", job, "materials", version, ("0" | "1") as side, index]:
                    model = queue.preview_models(job, int(version))[int(side)]
                    self.send_texture(image_at(queue.folder(job), model, int(index)))
                case ["api", "jobs", job, "files", *names] if names:
                    base = queue.folder(job)
                    path = base.joinpath(*map(filename, names)).resolve()
                    if not path.is_relative_to(base.resolve()) or path.suffix.lower() not in {
                        ".glb", ".png", ".jpg", ".jpeg", ".webp", ".md", ".json", ".zip",
                    }:
                        raise FileNotFoundError("预览文件不可用")
                    self.send_file(path, urlsplit(self.path).query == "download=1")
                case _:
                    raise FileNotFoundError("页面不存在")
        except (TypeError, ValueError, OSError) as error:
            self.failure(error)

    def do_POST(self) -> None:
        try:
            queue = self.server.queue
            match self.segments():
                case ["api", "jobs"]:
                    self.respond(201, {"id": queue.create(self.body())})
                case ["api", "jobs", job, "submit"]:
                    queue.submit(job)
                    self.respond(202, {})
                case ["api", "jobs", job, "revisions"]:
                    self.respond(202, {"version": queue.extend(job, self.body())})
                case _:
                    raise FileNotFoundError("操作不存在")
        except (TypeError, ValueError, OSError) as error:
            self.failure(error)

    def do_PUT(self) -> None:
        try:
            match self.segments():
                case ["api", "jobs", job, "input", name]:
                    self.upload(job, filename(name))
                    self.respond(201, {})
                case _:
                    raise FileNotFoundError("上传路径不存在")
        except (ValueError, OSError) as error:
            self.failure(error)

    def upload(self, job: str, name: str) -> None:
        queue = self.server.queue
        remaining = self.length(UPLOAD_LIMIT)
        with queue.connection() as db:
            entry = queue.get(db, job)
            state = db.execute("SELECT status FROM revisions WHERE job=? AND version=1", (job,)).fetchone()
            if name not in json.loads(entry["files"]) or state["status"] != "uploading":
                raise ValueError("文件不属于当前上传")
        target = queue.folder(job) / "input" / name
        partial = target.with_name(f".{uuid.uuid4().hex}.upload")
        try:
            with partial.open("xb") as stream:
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("上传中断")
                    stream.write(chunk)
                    remaining -= len(chunk)
            with queue.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                state = db.execute("SELECT status FROM revisions WHERE job=? AND version=1", (job,)).fetchone()
                if state["status"] != "uploading":
                    raise ValueError("素材已冻结")
                partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)

    def failure(self, error: Exception) -> None:
        if isinstance(error, (BrokenPipeError, ConnectionResetError)):
            return
        status = 404 if isinstance(error, FileNotFoundError) else 403 if isinstance(error, PermissionError) else 400
        self.respond(status, {"error": str(error)})


def codex_executable(override: Path | None) -> Path:
    if override:
        return override.resolve(strict=True)
    native = shutil.which("codex.exe")
    if not native and os.name == "nt" and (local := os.environ.get("LOCALAPPDATA")):
        builds = list((Path(local) / "OpenAI/Codex/bin").glob("*/codex.exe"))
        if builds:
            native = str(max(builds, key=lambda binary: binary.stat().st_mtime))
    cli = native or shutil.which("codex")
    if not cli:
        raise FileNotFoundError("找不到 Codex CLI。请使用 --codex 指定本机可执行文件。")
    return Path(cli)


@contextmanager
def lock_queue(data: Path) -> Iterator[None]:
    with (data / "service.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def serve(root: Path, data: Path, port: int, codex_path: Path | None) -> None:
    codex = codex_executable(codex_path)
    if not (STATIC / "node_modules/@google/model-viewer/dist/model-viewer.min.js").is_file():
        raise FileNotFoundError("缺少 3D 预览组件。先运行 pnpm --dir src/reseam/workbench_ui install。")
    data = data.resolve()
    data.mkdir(parents=True, exist_ok=True)
    with lock_queue(data):
        queue = Queue(data)
        with WorkbenchServer(port, queue) as server:
            threading.Thread(target=queue.work, args=(root, codex), daemon=True).start()
            print(f"ReSeam 工作台  http://127.0.0.1:{server.server_port}", flush=True)
            print(f"任务数据  {data}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                return
