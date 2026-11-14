"""Read-only browser viewer for the latest emulator frame.

Start it in the background, then open http://127.0.0.1:8765. The harness stays
in control; the page only polls states/live.png.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "states/live.png"
PORT = 8765

HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>pokellmon live</title>
<style>
  html, body { height: 100%; margin: 0; background: #111; color: #aaa;
               font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; }
  body { display: flex; flex-direction: column; align-items: center;
         justify-content: center; gap: 8px; }
  img { width: 720px; height: 480px; image-rendering: pixelated;
        background: #000; border: 1px solid #333; }
</style>
</head>
<body>
<img id="frame" alt="emulator">
<div>pokellmon live · read-only</div>
<script>
  const frame = document.getElementById('frame');
  const tick = () => { frame.src = '/live.png?t=' + Date.now(); };
  tick();
  setInterval(tick, 250);
</script>
</body>
</html>
""".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.startswith("/live.png"):
            try:
                data = FRAME.read_bytes()
            except FileNotFoundError:
                self.send_error(404, "no frame yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(HTML)))
            self.end_headers()
            self.wfile.write(HTML)
            return
        self.send_error(404)

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
