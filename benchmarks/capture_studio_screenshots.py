"""Capture high-DPI headless Chromium screenshots of OmniGraphRAG Studio + Sentry Trace Waterfall."""

from __future__ import annotations

import functools
import http.server
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "engine"
STUDIO_OUT_DIR = REPO_ROOT / "studio" / "out"
OUT_DIR = REPO_ROOT / "docs" / "images"


def wait_for_http(url: str, timeout_s: float = 35.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status < 500:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (STUDIO_OUT_DIR / "index.html").is_file():
        raise RuntimeError(
            f"Missing static export at {STUDIO_OUT_DIR}. Run GITHUB_PAGES=true npm run build first."
        )

    with tempfile.TemporaryDirectory() as serve_root:
        mounted = Path(serve_root) / "omnigraph-rag"
        shutil.copytree(STUDIO_OUT_DIR, mounted)

        handler = functools.partial(QuietHandler, directory=serve_root)
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 4173), handler)
        server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        server_thread.start()

        engine_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            cwd=str(ENGINE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        try:
            wait_for_http("http://127.0.0.1:8000/health", timeout_s=30.0)
            wait_for_http("http://127.0.0.1:4173/omnigraph-rag/", timeout_s=10.0)

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    viewport={"width": 1560, "height": 980},
                    device_scale_factor=2,
                )
                page = context.new_page()
                page.goto(
                    "http://127.0.0.1:4173/omnigraph-rag/",
                    wait_until="networkidle",
                )

                page.wait_for_selector("text=Faithfulness", timeout=25000)
                page.wait_for_timeout(1200)

                # Screenshot 1: Full 3-Pane Studio + Sentry AI Agent Trace Waterfall
                shot1 = OUT_DIR / "studio-3pane-sentry-overview.png"
                page.screenshot(path=str(shot1), full_page=False)
                print("Saved:", shot1)

                # Trigger Before/After Bottleneck & Hallucination Catch Simulation
                sim_btn = page.locator(
                    "button:has-text('Simulate Before/After Bottleneck')"
                )
                sim_btn.click()
                page.wait_for_selector("text=Hallucination Blocked", timeout=25000)
                page.wait_for_timeout(800)

                # Select "After: Parallel + Pruned" trace & 2-hop graph expander span
                after_pill = page.locator(
                    "button:has-text('After: Parallel + Pruned')"
                ).first
                if after_pill.count() > 0:
                    after_pill.click()
                    page.wait_for_timeout(350)
                graph_span = page.locator(
                    "#sentry-trace-drawer button:has-text('knowledge_graph_2hop_expander')"
                ).first
                if graph_span.count() > 0:
                    graph_span.click()
                    page.wait_for_timeout(350)

                shot2 = OUT_DIR / "sentry-waterfall-parallel-optimized.png"
                page.locator("#sentry-trace-drawer").screenshot(path=str(shot2))
                print("Saved:", shot2)

                # Select "Hallucination Blocked" trace & mathematical_claim_verifier span
                hall_pill = page.locator(
                    "button:has-text('Hallucination Blocked')"
                ).first
                if hall_pill.count() > 0:
                    hall_pill.click()
                    page.wait_for_timeout(350)
                ver_span = page.locator(
                    "#sentry-trace-drawer button:has-text('mathematical_claim_verifier')"
                ).first
                if ver_span.count() > 0:
                    ver_span.click()
                    page.wait_for_timeout(350)

                shot3 = OUT_DIR / "sentry-hallucination-verifier-span.png"
                page.locator("#sentry-trace-drawer").screenshot(path=str(shot3))
                print("Saved:", shot3)

                browser.close()
        finally:
            httpd.shutdown()
            try:
                engine_proc.terminate()
                engine_proc.wait(timeout=5)
            except Exception:
                try:
                    engine_proc.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
