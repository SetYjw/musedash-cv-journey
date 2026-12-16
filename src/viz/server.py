"""Loopback-only server for the teaching visualizer."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs

from .course import COURSE
from .prober import run_probe
from .progress import ApiError, get_progress
from .sources import get_code
from .tracer import trace


_WEB_ROOT = Path(__file__).resolve().parent / "web"
_STATIC_FILES = {"/":"index.html","/styles.css":"styles.css","/app.js":"app.js"}
for folder,suffix,names in (
    ("css","css","tokens layout components"),
    ("js","js","api store code_pane inspector shape step_bar"),
    ("js/views","js","index image_raw transform_compare batch_stack flatten_mlp fmap_strip logits_bars "
                     "loss_scalar grad_panel param_delta eval_branch capsule_autograd capsule_layout capsule_live"),
):
    for name in names.split():
        filename = f"{folder}/{name}.{suffix}"
        _STATIC_FILES["/"+filename] = filename
_COMPUTE_LOCK = Lock()


def _unique(pairs):
    result = dict(pairs)
    if len(result)!=len(pairs):
        raise ApiError(400,"duplicate_key","JSON 字段不能重复。")
    return result


def _invalid_constant(value):
    raise ValueError


def _compute(fn, *args, **kwargs):
    if not _COMPUTE_LOCK.acquire(timeout=10):
        raise ApiError(503, "busy", "正在计算，请稍后重试。")
    try:
        return fn(*args, **kwargs)
    finally:
        _COMPUTE_LOCK.release()


def create_server(project_root: Path | str, host: str="127.0.0.1", port: int=8765):
    if host!="127.0.0.1":
        raise ValueError("可视化服务仅支持绑定 127.0.0.1。")
    root = Path(project_root).resolve()

    class VizHandler(BaseHTTPRequestHandler):
        def _send(self,status,body,mime):
            self.send_response(status)
            self.send_header("Content-Type",mime+"; charset=utf-8")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self,status,payload):
            data = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
            self._send(status,data,"application/json")

        def _body(self):
            if len(self.headers.get_all("Content-Type",[]))!=1 or self.headers.get_content_type()!="application/json":
                raise ApiError(415,"unsupported_media_type","请提交 JSON 请求体。")
            lengths = self.headers.get_all("Content-Length",[])
            if "Transfer-Encoding" in self.headers or len(lengths)!=1 or not lengths[0].isascii() or not lengths[0].isdigit():
                raise ApiError(400,"bad_request","请求体长度无效。")
            if len(lengths[0].lstrip("0"))>5 or int(lengths[0].lstrip("0") or 0)>16384:
                raise ApiError(413,"too_large","请求体过大。")
            try:
                size = int(lengths[0])
                raw = self.rfile.read(size)
                data = json.loads(raw.decode("utf-8"),object_pairs_hook=_unique,parse_constant=_invalid_constant)
                if len(raw)!=size or not isinstance(data,dict):
                    raise ValueError
                return data
            except (ValueError,RecursionError):
                raise ApiError(400,"bad_request","请提交有效的 JSON 对象。") from None

        def _post(self):
            if self.path not in ("/api/trace","/api/probe"):
                raise ApiError(404,"not_found","找不到该地址。")
            data = self._body()
            if self.path == "/api/trace":
                return _compute(trace, root, data)
            if data.keys() - {"probe_id", "revision"}:
                raise ApiError(400, "unknown_field", "请求含有未知字段。")
            if not isinstance(data.get("revision", ""), str):
                raise ApiError(400, "bad_request", "请检查文件版本。")
            return _compute(run_probe, data.get("probe_id"), root, data.get("revision"))

        def _dispatch(self):
            port = self.server.server_port
            allowed = {f"localhost:{port}",f"127.0.0.1:{port}"}
            hosts = self.headers.get_all("Host",[])
            if len(hosts)!=1 or hosts[0].lower() not in allowed:
                raise ApiError(403,"forbidden_host","请使用本机服务地址访问。")
            origins = self.headers.get_all("Origin",[])
            if origins and (len(origins)!=1 or origins[0] not in {"http://"+h for h in allowed}):
                raise ApiError(403,"forbidden_origin","仅允许本机页面访问。")
            if self.command=="POST":
                return self._json(200,self._post())
            path,_,query = self.path.partition("?")
            if path in _STATIC_FILES:
                target = (_WEB_ROOT/_STATIC_FILES[path]).resolve()
                if not target.is_relative_to(_WEB_ROOT):
                    raise ApiError(403,"forbidden_path","静态资源路径无效。")
                if target.is_file():
                    mime = {".js":"text/javascript",".html":"text/html",".css":"text/css"}[target.suffix]
                    return self._send(200,target.read_bytes(),mime)
            if path in ("/api/course", "/api/progress") and query:
                raise ApiError(400, "unknown_field", "这个地址不需要额外参数。")
            if path == "/api/course":
                return self._json(200, COURSE)
            if path == "/api/progress":
                return self._json(200, get_progress(root))
            if path == "/api/code":
                try:
                    q = parse_qs(query, keep_blank_values=True, strict_parsing=True, errors="strict", max_num_fields=5)
                    if q.keys() - {"stage", "doc", "step", "mode", "revision"}:
                        raise ApiError(400, "unknown_field", "请求含有未知字段。")
                    if not {"stage", "doc"} <= q.keys() or any(len(v)!=1 or not v[0] for v in q.values()):
                        raise ValueError
                except ValueError:
                    raise ApiError(400, "bad_request", "请指定唯一的阶段和文档。") from None
                return self._json(200, _compute(get_code, root, **{k:v[0] for k,v in q.items()}))
            raise ApiError(404,"not_found","找不到该地址。")

        def do_GET(self):
            try:
                self._dispatch()
            except ApiError as exc:
                self._json(exc.status,exc.payload)
            except ConnectionError:
                pass
            except Exception:
                logging.exception("Visualizer request failed")
                self._json(500,dict(code="internal_error",error="服务暂时无法返回结果。"))

        do_POST = do_GET

    return ThreadingHTTPServer((host,port),VizHandler)
