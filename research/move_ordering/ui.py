"""Local board and fixed-depth comparison. Clients send a legal move history."""

import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'engine'))   # engine modules live in engine/
from board import Board, START, uci
from run import models
from search import Search


def serve(out, port):
    engines = models(out)
    html = Path(__file__).with_name("board.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data, kind="application/json; charset=utf-8"):
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/":
                return self.reply(404, {})
            self.reply(200, html, "text/html; charset=utf-8")

        def do_POST(self):
            if self.path != "/api":
                return self.reply(404, {})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size < 8192:
                    raise ValueError("Invalid request size")
                req = json.loads(self.rfile.read(size))
                b = Board(req.get("fen") or START)
                for name in req.get("history", []):
                    if b.draw():
                        raise ValueError("Ván đã hòa.")
                    legal = {uci(m): m for m in b.legal()}
                    if name not in legal:
                        raise ValueError("Nước không hợp lệ: " + name)
                    b.push(legal[name])
                moves = b.legal()
                status = (
                    "Hòa"
                    if b.draw()
                    else ("Đen thắng" if b.side == 1 else "Đỏ thắng")
                    if not moves
                    else ""
                )
                answer = dict(
                    board=b.a,
                    side=b.side,
                    legal=[] if status else [uci(m) for m in moves],
                    variants=list(engines),
                    status=status,
                    fen=b.fen(),
                )
                if not status and req.get("action") == "bot":
                    v = req.get("variant", "B")
                    answer["bot"] = Search(v, engines[v]).run(b, 24, 2)
                if not status and req.get("action") == "compare":
                    d = int(req.get("depth", 3))
                    if d not in (2, 3, 4):
                        raise ValueError("Depth must be 2–4")
                    results = {v: Search(v, w).run(b, d) for v, w in engines.items()}
                    if len({r["score"] for r in results.values()}) != 1:
                        raise RuntimeError("Root score mismatch")
                    answer["results"] = results
                self.reply(200, answer)
            except (ValueError, KeyError, TypeError, IndexError) as e:
                self.reply(400, dict(error=str(e)))
            except RuntimeError as e:
                self.reply(500, dict(error=str(e)))

    print(f"Mở http://127.0.0.1:{port} — {', '.join(engines)}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
