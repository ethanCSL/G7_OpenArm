"""Hugging Face as far as its own library needs it to send and fetch a dataset, in memory.

The library is pointed here by HF_ENDPOINT, so a test sees what would really be sent."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

TOKEN = "hf_not_a_real_one"


class Hub:
    """``versions``: by repository, what every commit left there: commit -> path -> bytes."""

    def __init__(self, account: str = "me") -> None:
        self.account = account
        self.private: dict[str, bool] = {}
        self.versions: dict[str, dict[str, dict[str, bytes]]] = {}
        self.sent: list[str] = []  # the sums of the large files that had to be sent
        self.down = False
        self._large: dict[str, bytes] = {}
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self.address = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def add(self, repo: str, files: dict[str, bytes], private: bool = True) -> str:
        commit = hashlib.sha1(repr((repo, sorted(files.items()))).encode()).hexdigest()
        self.private[repo] = private
        self.versions.setdefault(repo, {})[commit] = files
        return commit

    def files(self, repo: str) -> dict[str, bytes]:
        return [*self.versions[repo].values()][-1]

    # ------------------------------------------------------------- answers

    def answer(self, method: str, path: str, body: bytes, token: str) -> tuple[int, dict, bytes]:
        def say(data: object, code: int = 200, **headers: str) -> tuple[int, dict, bytes]:
            return code, headers, json.dumps(data).encode()

        if self.down:
            return say({"error": "maintenance"}, 503)
        if token != f"Bearer {TOKEN}":
            return say({"error": "Invalid username or password."}, 401)
        if path == "/api/whoami-v2":
            return say({"type": "user", "name": self.account, "orgs": []})
        if path == "/api/validate-yaml":
            return say({"errors": [], "warnings": []})
        if path == "/api/repos/create":
            asked = json.loads(body)
            repo = f"{asked.get('organization') or self.account}/{asked['name']}"
            self.add(repo, {".gitattributes": b"*.mp4 lfs"}, asked["visibility"] == "private")
            return say({"url": f"{self.address}/datasets/{repo}"})
        if m := re.fullmatch(r"/large/(\w+)", path):
            self._large[m[1]] = body
            self.sent.append(m[1])
            assert hashlib.sha256(body).hexdigest() == m[1]
            return say({})
        m = re.match(r"/(?:api/)?datasets/([\w.-]+/[\w.-]+?)(?:\.git)?(/.*)?$", path)
        assert m, path
        repo, rest = m[1], m[2] or ""
        if repo not in self.versions:
            return say({"error": "Repository not found"}, 404, **{"X-Error-Code": "RepoNotFound"})
        return self._about(repo, rest, body, say)

    def _about(self, repo: str, rest: str, body: bytes, say) -> tuple[int, dict, bytes]:
        commit, files = [*self.versions[repo].items()][-1]
        if rest == "" or rest.startswith("/revision/"):
            siblings = [{"rfilename": name} for name in files]
            about = {"id": repo, "private": self.private[repo], "sha": commit}
            return say(about | {"siblings": siblings, "tags": [], "downloads": 0, "likes": 0})
        if rest == "/settings":
            self.private[repo] = json.loads(body)["visibility"] == "private"
            return say({"private": self.private[repo]})
        if rest.startswith("/tree/"):
            sums = {name: hashlib.sha1(data).hexdigest() for name, data in files.items()}
            return say(
                [
                    {"type": "file", "path": name, "size": len(data), "oid": sums[name]}
                    for name, data in files.items()
                ]
            )
        if rest.startswith("/preupload/"):
            kinds = {True: "lfs", False: "regular"}
            asked = [one["path"] for one in json.loads(body)["files"]]
            large = {path: kinds[path.endswith((".mp4", ".parquet"))] for path in asked}
            return say(
                {
                    "files": [
                        {"path": path, "uploadMode": kind, "shouldIgnore": False}
                        for path, kind in large.items()
                    ]
                }
            )
        if rest == "/info/lfs/objects/batch":
            objects = []
            for one in json.loads(body)["objects"]:
                wanted = {"upload": {"href": f"{self.address}/large/{one['oid']}"}}
                known = one["oid"] in self._large
                objects.append(one | ({} if known else {"actions": wanted}))
            return say({"transfer": "basic", "objects": objects})
        if rest.startswith("/commit/"):
            new = dict(files)
            for line in body.splitlines():
                one = json.loads(line)
                value = one["value"]
                if one["key"] == "file":
                    new[value["path"]] = base64.b64decode(value["content"])
                elif one["key"] == "lfsFile":
                    new[value["path"]] = self._large[value["oid"]]
                elif one["key"] == "deletedFile":
                    del new[value["path"]]
            commit = self.add(repo, new, self.private[repo])
            url = f"{self.address}/datasets/{repo}/commit/{commit}"
            return say({"success": True, "commitOid": commit, "commitUrl": url})
        if m := re.fullmatch(r"/resolve/(\w+)/(.+)", rest):
            commit = commit if m[1] == "main" else m[1]
            data = self.versions[repo][commit][m[2]]
            tag = f'"{hashlib.sha256(data).hexdigest()}"'
            return 200, {"ETag": tag, "X-Repo-Commit": commit}, data
        raise AssertionError(rest)

    def _handler(hub) -> type[BaseHTTPRequestHandler]:
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _do(self) -> None:
                size = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(size)
                path = unquote(urlsplit(self.path).path)
                token = self.headers.get("Authorization", "")
                if path.startswith("/large/"):
                    token = f"Bearer {TOKEN}"  # such an address is enough, as with the real one
                code, headers, data = hub.answer(self.command, path, body, token)
                self.send_response(code)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_HEAD = _do

            def log_message(self, *args: object) -> None:
                pass

        return Handler
