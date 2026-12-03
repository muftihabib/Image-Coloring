"""Headless browser smoke test: colorize an image in Edge/Chromium and save the result."""
import base64
import functools
import http.server
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
img = sys.argv[1]; out = sys.argv[2]
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "web"))
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8123), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1100, "height": 900})
    pg.on("console", lambda m: print("console:", m.text[:200]))
    pg.goto(sys.argv[3] if len(sys.argv)>3 else "http://127.0.0.1:8123/index.html")
    pg.wait_for_function("document.getElementById('status').textContent === 'model ready'", timeout=240000)
    print("status:", pg.inner_text("#status"))
    pg.set_input_files("#file", img)
    pg.wait_for_selector("#result:not([hidden])", timeout=300000)
    print("meta:", pg.inner_text("#meta"))
    src = pg.get_attribute("#after", "src")
    Path(out).write_bytes(base64.b64decode(src.split(",")[1]))
    pg.screenshot(path=str(Path(out).with_suffix(".png")))
    b.close()
