"""Loopback-only, review-only reader. A single owner serializes SQLite and model use."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
import sqlite3
import threading
import time
import webbrowser

from sources import MODELS
from studio.engine import EXAMPLE, PERSONAL, LocalBook, Models, clean
from studio.assessment import assess

ROOT = Path(__file__).resolve().parent
PUBLIC = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/main.js": ("main.js", "text/javascript")}
MAX_BODY = 100_000


def storage():
    base = os.environ.get("LOCALAPPDATA")
    location = Path(base) if base else Path.home()/".local"/"share"
    return location/"RecallLab"/"M4"/"memories.sqlite3"


class Workspace:
    def __init__(self, path, models):
        self.path, self.models = path, models
        self.book = None
        self.select(PERSONAL)
        self.select(EXAMPLE)
        self.book.examples()

    def select(self, project):
        if self.book and self.book.project == project:
            return
        current = LocalBook(self.path, project, self.models)
        if self.book:
            self.book.close()
        self.book = current

    def close(self):
        if self.book:
            self.book.close()
            self.book = None

    def request(self, data):
        action = data.get("action")
        if action not in ("state", "project", "language", "add", "search", "feedback", "visibility",
                          "forget", "reset", "assess"):
            raise ValueError("未知操作")
        project = clean(data.get("project"), 72, "项目")
        if action == "project":
            if project in (PERSONAL, EXAMPLE):
                raise ValueError("请换一个项目名称")
        else:
            exists = self.book.db.execute("SELECT 1 FROM m4_project WHERE name=?", (project,)).fetchone()
            if not exists:
                raise ValueError("请先建立项目")
        self.select(project)
        book = self.book
        if action == "add":
            book.add(data.get("session"), data.get("pointer"), data.get("anchor"), data.get("note", ""))
        elif action == "search":
            return book.search(data.get("query"), data.get("mode", "equal"))
        elif action == "assess":
            return assess(book)
        elif action == "feedback":
            book.feedback(data["uid"], data["query"], data["label"])
        elif action == "visibility":
            book.deprecate(data["uid"], data["hidden"])
        elif action == "forget":
            if not book.forget(data["uid"]):
                raise ValueError("此入口不存在")
        elif action == "language":
            book.set_language(data["language"])
        elif action == "reset":
            book.examples(reset=True)
        return book.state()


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, path, folder, idle=7200):
        super().__init__(("127.0.0.1", 0), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = "http://"+self.host
        self.secret = secrets.token_urlsafe(32)
        self.started = self.last = time.monotonic()
        self.idle = idle
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.owner = self.worker.submit(Workspace, path, Models(folder)).result()

    def url(self):
        return self.origin+"/#"+self.secret

    def service_actions(self):
        if time.monotonic()-self.last > self.idle:
            self.last = time.monotonic()
            threading.Thread(target=self.shutdown, daemon=True).start()

    def server_close(self):
        if hasattr(self, "owner"):
            self.worker.submit(self.owner.close).result()
            self.worker.shutdown()
        super().server_close()

    def get_request(self):
        client, source = super().get_request()
        client.settimeout(8)
        return client, source


class Handler(BaseHTTPRequestHandler):
    server_version = "RecallLab"
    sys_version = ""

    def log_message(self, *args):
        pass

    def send_bytes(self, status, body, mime="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'; form-action 'none'; img-src 'self' data:")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def payload(self, status, value):
        self.send_bytes(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf8"), "application/json")

    def do_GET(self):
        if self.headers.get("Host") != self.server.host or self.path not in PUBLIC:
            self.send_bytes(404, b"not found")
            return
        name, mime = PUBLIC[self.path]
        self.send_bytes(200, (ROOT/name).read_bytes(), mime)

    def do_POST(self):
        if (self.path != "/api" or self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != self.server.origin
                or self.headers.get_content_type() != "application/json"
                or not secrets.compare_digest(self.headers.get("X-Recall", "").encode(), self.server.secret.encode())):
            self.payload(403, {"error": "请使用本次启动时打开的页面"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                raise ValueError("请求大小超限")
            body = json.loads(self.rfile.read(size).decode("utf8"))
            if not isinstance(body, dict):
                raise ValueError("请求格式有误")
            self.server.last = time.monotonic()
            if body.get("action") == "stop":
                self.payload(200, {"ok": True})
                self.server.shutdown()
                return
            result = self.server.worker.submit(self.server.owner.request, body).result()
            self.payload(200, result)
        except (ValueError, TypeError, KeyError, UnicodeError, socket.timeout) as error:
            message = str(error) if type(error) is ValueError and any(ord(char) > 127 for char in str(error)) else "输入无效，请检查内容"
            self.payload(400, {"error": message})
        except (ImportError, FileNotFoundError):
            self.payload(503, {"error": "未找到本地语义模型或依赖，可切换为普通词项"})
        except sqlite3.Error:
            self.payload(409, {"error": "数据库操作未成功，请检查权限或重试"})
        except Exception:
            self.payload(500, {"error": "本地处理未完成，请检查版本与模型文件"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=storage())
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    args.db.parent.mkdir(exist_ok=True, parents=True)
    with LocalServer(args.db, args.models) as server:
        print("回想 M4 · 仅本机运行，关闭此窗口或在页面中点「退出」可停止。", flush=True)
        if args.no_browser or not webbrowser.open(server.url(), new=2):
            print(server.url(), flush=True)
        try:
            server.serve_forever(poll_interval=.25)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
