"""Browser smoke test: launches the real FastAPI app with uvicorn, drives
index.html with a real headless browser, and asserts the page shows live
API data (not any hardcoded placeholder) and the core user flows work.
Requires `playwright install chromium` (see requirements-dev.txt / CI).
"""

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_server():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.index:app", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base_url = f"http://127.0.0.1:{port}"
    import urllib.request

    for _ in range(10):
        try:
            urllib.request.urlopen(base_url + "/api/health", timeout=1)
            break
        except Exception:
            time.sleep(1)
    else:
        proc.terminate()
        pytest.fail("Server process did not start in time")

    # /api/health reports cached readiness without forcing initialization
    # (by design - a health probe shouldn't pay full pipeline/RAG-build cost
    # on every ping), so wait on the endpoint that actually triggers and
    # completes orchestrator construction before handing the server to a
    # test that expects live KPI data to already be queryable.
    for _ in range(60):
        try:
            resp = urllib.request.urlopen(base_url + "/api/analytics", timeout=10)
            if resp.status == 200:
                break
        except Exception:
            time.sleep(1)
    else:
        proc.terminate()
        pytest.fail("Orchestrator did not become ready (via /api/analytics) in time")
    yield base_url
    proc.terminate()
    proc.wait(timeout=10)


def test_dashboard_loads_with_real_kpis_no_console_errors(live_server):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(live_server + "/", wait_until="networkidle")
        page.wait_for_timeout(1500)

        kpi_text = page.locator("#kpi-grid").inner_text()
        assert "96,508,360" in kpi_text  # real completed net revenue, not a placeholder
        assert "18.42M" not in kpi_text  # the old hardcoded scaffold value must be gone
        assert "Earbuds Pro" not in page.content()  # old fake placeholder product
        assert errors == []
        browser.close()


def test_multi_agent_example_button_produces_real_trace(live_server):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(live_server + "/", wait_until="networkidle")
        page.click("button[data-tab='agents']")
        page.wait_for_timeout(300)
        page.locator("#example-queries button").nth(
            2
        ).click()  # "refund policy" official query
        page.wait_for_timeout(1500)
        result_text = page.locator("#agent-result").inner_text()
        assert "Knowledge Agent" in result_text
        browser.close()


def test_policy_qa_shows_citations(live_server):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(live_server + "/", wait_until="networkidle")
        page.click("button[data-tab='policy']")
        page.click("#rag-btn")
        page.wait_for_timeout(1200)
        result_text = page.locator("#rag-result").inner_text()
        assert "Supported" in result_text
        assert "Sources:" in result_text
        browser.close()


def test_mobile_viewport_renders_without_horizontal_scroll(live_server):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 375, "height": 812})
        page.goto(live_server + "/", wait_until="networkidle")
        page.wait_for_timeout(500)
        scroll_width = page.evaluate("document.documentElement.scrollWidth")
        client_width = page.evaluate("document.documentElement.clientWidth")
        assert scroll_width <= client_width + 5
        browser.close()
