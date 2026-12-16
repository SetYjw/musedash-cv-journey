"""Serve the local pipeline visualizer and its read-only repository APIs."""

from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs

from .catalog import get_catalog
from .prober import list_probe_ids, run_probe
from .scanner import scan_progress


_WEB_ROOT = Path(__file__).resolve().parent / "web"
_STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_SOURCE_DIRECTORIES = {"src", "solutions", "scripts", "configs", "docs"}
_PROBE_MODES = {"auto", "learner", "solution"}
_PROBE_LOCK = Lock()
_MAX_REQUEST_BYTES = 16 * 1024
_LOG = logging.getLogger(__name__)


def create_server(
    project_root: Path | str, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    """Create a bound server. The caller owns its serving and shutdown lifecycle."""
    if host != "127.0.0.1":
        raise ValueError("可视化服务仅支持绑定 127.0.0.1。")
    root = Path(project_root).resolve()

    class VizHandler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: HTTPStatus, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _error(self, status: HTTPStatus, message: str) -> None:
            self._json(status, {"error": message})

        def _is_local_request(self) -> bool:
            actual_port = self.server.server_address[1]
            allowed = {f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"}
            if actual_port == 80:
                allowed.update(("127.0.0.1", "localhost"))
            hosts = self.headers.get_all("Host", [])
            if len(hosts) == 1 and hosts[0].lower() in allowed:
                return True
            self._error(HTTPStatus.FORBIDDEN, "请使用本机服务地址访问。")
            return False

        def do_GET(self) -> None:
            if not self._is_local_request():
                return

            path, _, query = self.path.partition("?")
            if path in _STATIC_FILES:
                filename, content_type = _STATIC_FILES[path]
                try:
                    body = (_WEB_ROOT / filename).read_bytes()
                except OSError:
                    self._error(HTTPStatus.NOT_FOUND, "静态资源不可用。")
                    return
                self._send(HTTPStatus.OK, body, content_type)
            elif path == "/api/state":
                self._get_state()
            elif path == "/api/source":
                self._get_source(query)
            else:
                self._error(HTTPStatus.NOT_FOUND, "找不到该地址。")

        def _get_state(self) -> None:
            try:
                progress = scan_progress(root)
                payload = {
                    **get_catalog(),
                    "progress": progress,
                    "recommended_stage_id": progress["recommended_stage_id"],
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception:
                _LOG.exception("Could not build visualizer state")
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "暂时无法读取管线进度。")
                return
            self._json(HTTPStatus.OK, payload)

        def _get_source(self, query: str) -> None:
            try:
                params = parse_qs(
                    query,
                    keep_blank_values=True,
                    strict_parsing=True,
                    errors="strict",
                    max_num_fields=8,
                )
            except ValueError:
                self._error(HTTPStatus.BAD_REQUEST, "源码查询参数无效。")
                return

            files = params.get("file", [])
            if len(files) != 1:
                self._error(HTTPStatus.BAD_REQUEST, "请提供一个 file 参数。")
                return

            filename = files[0]
            parts = filename.split("/")
            if (
                len(parts) < 2
                or "\\" in filename
                or ":" in filename
                or any(ord(char) < 32 or ord(char) == 127 for char in filename)
                or any(not part or part.endswith((".", " ")) for part in parts)
            ):
                self._error(HTTPStatus.BAD_REQUEST, "请使用仓库内的相对文件路径。")
                return
            if parts[0] not in _SOURCE_DIRECTORIES:
                self._error(HTTPStatus.FORBIDDEN, "此目录未开放源码读取。")
                return

            try:
                target = root.joinpath(*parts).resolve()
                if not target.is_relative_to(root / parts[0]):
                    self._error(HTTPStatus.FORBIDDEN, "文件路径超出允许的目录。")
                    return
                if not target.is_file():
                    self._error(HTTPStatus.NOT_FOUND, "找不到指定文件。")
                    return
                content = target.read_text(encoding="utf-8-sig")
            except UnicodeError:
                self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "该文件无法按 UTF-8 文本读取。")
                return
            except (OSError, RuntimeError, ValueError):
                self._error(HTTPStatus.BAD_REQUEST, "无法读取指定的文件路径。")
                return

            self._json(
                HTTPStatus.OK,
                {"file": filename, "lines": len(content.splitlines()), "content": content},
            )

        def do_POST(self) -> None:
            if not self._is_local_request():
                return
            if self.path != "/api/probe":
                self._error(HTTPStatus.NOT_FOUND, "找不到该地址。")
                return
            if self.headers.get_content_type() != "application/json":
                self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "请提交 JSON 请求体。")
                return

            lengths = self.headers.get_all("Content-Length", [])
            try:
                if self.headers.get("Transfer-Encoding") or len(lengths) != 1:
                    raise ValueError
                size = int(lengths[0])
                if size <= 0:
                    raise ValueError
            except ValueError:
                self._error(HTTPStatus.BAD_REQUEST, "请求体长度无效。")
                return
            if size > _MAX_REQUEST_BYTES:
                self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "请求体过大。")
                return

            try:
                request = json.loads(self.rfile.read(size).decode("utf-8"))
                if not isinstance(request, dict):
                    raise ValueError
            except (ValueError, RecursionError):
                self._error(HTTPStatus.BAD_REQUEST, "请求体必须是有效的 JSON 对象。")
                return

            probe_id = request.get("probe_id")
            mode = request.get("mode", "auto")
            if not isinstance(probe_id, str) or probe_id not in list_probe_ids():
                self._error(HTTPStatus.BAD_REQUEST, "未知的探测标识。")
                return
            if not isinstance(mode, str) or mode not in _PROBE_MODES:
                self._error(HTTPStatus.BAD_REQUEST, "探测模式应为 auto、learner 或 solution。")
                return

            try:
                # Learner modules may be reloaded during a probe. Serialize those calls.
                with _PROBE_LOCK:
                    result = run_probe(probe_id, mode, root)
                body = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except Exception:
                _LOG.exception("Probe failed for %s in %s mode", probe_id, mode)
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "探测服务暂时无法返回结果。")
                return
            self._send(HTTPStatus.OK, body, "application/json; charset=utf-8")

    return ThreadingHTTPServer((host, port), VizHandler)
