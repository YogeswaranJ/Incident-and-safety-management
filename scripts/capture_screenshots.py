"""Start Streamlit, navigate cleanly to all 13 live tabs + Live Sim & RAG, capture crisp screenshots, and exit."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent.parent
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUT_DIR = Path(r"C:\Users\yoges\.gemini\antigravity\brain\d96e8cfe-bf90-4cfe-9b55-c6056171b41f\scratch\screenshots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_streamlit(url: str, timeout: int = 90) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("Streamlit did not start within timeout.")


def visit_tab(context, url: str, wait_text: str, out_path: Path, extra_wait: float = 2.0) -> None:
    page = context.new_page()
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_selector(".sg-navbar", timeout=60000)
        page.wait_for_function(
            f"() => document.body.innerText.includes({json.dumps(wait_text)})",
            timeout=60000,
        )
        time.sleep(extra_wait)
        page.screenshot(path=str(out_path), full_page=False)
    finally:
        page.close()


def main() -> None:
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str(Path(os.environ.get("TEMP", ".")) / "mpl")
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    cmd = [
        str(BASE_DIR / ".venv" / "Scripts" / "python.exe"),
        "-m",
        "streamlit",
        "run",
        str(BASE_DIR / "app.py"),
        "--server.port",
        "8507",
        "--server.headless",
        "true",
        "--server.address",
        "127.0.0.1",
    ]
    proc = subprocess.Popen(cmd, cwd=str(BASE_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    try:
        wait_for_streamlit("http://127.0.0.1:8507/_stcore/health", timeout=60)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 950}, device_scale_factor=1.5)

            base = "http://127.0.0.1:8507"
            only_missing_or_tail = os.getenv("CAPTURE_TAIL_ONLY", "0") == "1"

            if not only_missing_or_tail:
                # 1. Dashboard
                visit_tab(context, f"{base}/?tab=Dashboard&role=EHS+Head", "Executive AI Safety Narrative", OUT_DIR / "01_dashboard.png", extra_wait=3.0)

                # 2-3. Incidents + Live Sim
                page = context.new_page()
                page.goto(f"{base}/?tab=Incidents&role=EHS+Head", wait_until="domcontentloaded", timeout=60000)
                page.wait_for_selector(".sg-navbar", timeout=60000)
                page.wait_for_function("() => document.body.innerText.includes('Submit Incident')", timeout=60000)
                time.sleep(1.8)
                page.screenshot(path=str(OUT_DIR / "02_incidents_live_sim.png"), full_page=False)

                try:
                    page.get_by_text("Override duplicate check if flagged").click()
                except Exception:
                    pass
                page.get_by_label("Incident Description (min 15 chars)").fill(
                    f"Operator sustained hand laceration near stamping press guard during die jam clearing at {int(time.time())} without LOTO verification."
                )
                page.get_by_role("button", name="🚀 Submit Incident & Run Live AI Pipeline").click()
                sev_loc = page.get_by_text("Predicted Severity (XGBoost)")
                sev_loc.wait_for(timeout=45000)
                sev_loc.scroll_into_view_if_needed()
                time.sleep(1.5)
                page.screenshot(path=str(OUT_DIR / "03_live_sim_outputs.png"), full_page=False)
                page.close()

                visit_tab(context, f"{base}/?tab=Near-Misses&role=EHS+Head", "Submit Near-Miss", OUT_DIR / "04_near_misses.png", extra_wait=1.8)
                visit_tab(context, f"{base}/?tab=Investigations&role=EHS+Head", "Recent Investigation Records", OUT_DIR / "05_investigations.png", extra_wait=1.8)
                visit_tab(context, f"{base}/?tab=CAPA&role=EHS+Head", "CAPA Closure Rate", OUT_DIR / "06_capa.png", extra_wait=1.8)
                visit_tab(context, f"{base}/?tab=Hazards&role=EHS+Head", "Register New Workplace Hazard", OUT_DIR / "07_hazards.png", extra_wait=1.8)

                page = context.new_page()
                page.goto(f"{base}/?tab=Safety%20Q%26A&role=EHS+Head", wait_until="domcontentloaded", timeout=60000)
                page.wait_for_selector(".sg-navbar", timeout=60000)
                page.wait_for_function("() => document.body.innerText.includes('Ask Safety Assistant')", timeout=60000)
                time.sleep(1.5)
                page.get_by_label("Ask a Safety Compliance Question").fill(
                    "What is required before removing a machine guard during maintenance under Lockout/Tagout?"
                )
                page.get_by_role("button", name="Ask Safety Assistant").click()
                page.get_by_text("Grounded Answer").wait_for(timeout=30000)
                time.sleep(1.2)
                page.screenshot(path=str(OUT_DIR / "08_safety_qa.png"), full_page=False)
                page.close()

                visit_tab(context, f"{base}/?tab=Training&role=EHS+Head", "Compliance by Role", OUT_DIR / "09_training.png", extra_wait=1.8)

            # 10-14
            visit_tab(context, f"{base}/?tab=PPE&role=EHS+Head", "Compliance by PPE Type", OUT_DIR / "10_ppe.png", extra_wait=1.8)
            visit_tab(context, f"{base}/?tab=Audits&role=EHS+Head", "Average Audit Score", OUT_DIR / "11_audits.png", extra_wait=1.8)
            visit_tab(context, f"{base}/?tab=Analytics&role=EHS+Head", "Area Risk Ranking", OUT_DIR / "12_analytics_whatif.png", extra_wait=2.8)
            visit_tab(context, f"{base}/?tab=Reports&role=EHS+Head", "Download Compliance Tracking CSV", OUT_DIR / "13_reports.png", extra_wait=1.8)
            visit_tab(context, f"{base}/?tab=Admin&role=EHS+Head", "RBAC Matrix", OUT_DIR / "14_admin.png", extra_wait=2.0)

            page = None

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()

    files = sorted(p.name for p in OUT_DIR.glob("*.png"))
    print(f"Captured {len(files)} screenshots: {files}")


if __name__ == "__main__":
    main()
