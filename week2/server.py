"""로컬 검색 데모 서버 (표준 라이브러리 http.server).

실행: .\\venv\\Scripts\\python.exe server.py [포트]   -> http://127.0.0.1:8000
  GET /                 search_demo.html
  GET /api/search?q=&k= vector_search 결과
  GET /api/chunks       DB의 청크 전체
  GET /api/questions    test_questions.json
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import search

ROOT = Path(__file__).resolve().parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000


def all_chunks():
    _, col = search._load()
    r = col.get(include=["documents", "metadatas"])
    rows = [{"chunk_id": i, "page": m["page"], "section": m["section"], "clause": m["clause"], "text": d}
            for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]
    return sorted(rows, key=lambda x: x["chunk_id"])


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json; charset=utf-8", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/search_demo.html"):
                self._send((ROOT / "search_demo.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/search":
                qs = parse_qs(u.query)
                q = (qs.get("q", [""])[0]).strip()
                k = max(1, min(int(qs.get("k", ["5"])[0]), 66))
                self._send({"query": q, "results": search.vector_search(q, k) if q else []})
            elif u.path == "/api/chunks":
                self._send(all_chunks())
            elif u.path == "/api/questions":
                self._send((ROOT / "test_questions.json").read_bytes())
            else:
                self._send({"error": "not found"}, code=404)
        except Exception as e:
            self._send({"error": f"{type(e).__name__}: {e}"}, code=500)

    def log_message(self, fmt, *a):  # 콘솔 소음 줄이기
        pass


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    search._load()  # 모델을 미리 올려 첫 검색을 빠르게
    print(f"http://127.0.0.1:{PORT}  (종료: Ctrl+C)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
