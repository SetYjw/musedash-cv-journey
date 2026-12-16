"""Launch the local Muse Dash CV pipeline visualizer."""

import argparse
from pathlib import Path
import sys
from threading import Thread
import webbrowser


def main() -> int:
    parser = argparse.ArgumentParser(description="启动 Muse Dash CV 数据管线可视化工具。")
    parser.add_argument("--host", choices=("127.0.0.1",), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="启动后仅打印浏览地址。")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port 必须在 0 到 65535 之间。")

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from src.viz.server import create_server

    try:
        server = create_server(project_root, args.host, args.port)
    except OSError as exc:
        print(f"无法启动本地服务（{args.host}:{args.port}）\n{exc}", file=sys.stderr)
        return 1

    try:
        with server:
            url = f"http://{args.host}:{server.server_address[1]}/"
            print(f"已启动管线可视化工具，请访问 {url}", flush=True)
            print("网页中按 R 同步进度，终端中按 Ctrl+C 停止服务。", flush=True)
            if not args.no_browser:
                Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止管线可视化服务。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
