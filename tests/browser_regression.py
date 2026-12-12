"""Local browser acceptance. Run python -m tests.browser_regression --channel chrome.

Requires Playwright for Python and a local Chrome/Chromium installation. The panel
uses a disposable SQLite database, a fake CLI and synthetic account snapshots.
"""
from __future__ import annotations

import argparse
import gc
import math
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import uvicorn

from colab_panel.app import PanelServices, create_app
from colab_panel.config import ALLOWED_GPUS, GPU_HINTS, AppConfig
from colab_panel.db import PanelDatabase
from colab_panel.storage import CredentialVault
from tests.test_panel import MemorySecretStore


@contextmanager
def fixture():
    with tempfile.TemporaryDirectory(prefix="panel-browser-data-") as data:
        cfg = AppConfig(
            data_root=Path(data), access_key="local-fixture", gateway_port=0, use_wsl=False,
            auto_start_gateway=True, master_key="local-fixture-only",
        )
        db = PanelDatabase(cfg.db_path)
        vault = CredentialVault(cfg.data_root, store=MemorySecretStore())
        accounts = ["primary", "a" * 24, "b" * 24, "c" * 24]
        now = int(time.time())
        for i, aid in enumerate(accounts):
            db.upsert_account(aid, f"演示账号 {i + 1:02}", aid)
            db.record_sample(aid, 400 - 35 * i, 1.5 if i == 0 else 0, int(i == 0), at=now)
            vault.save_grant(aid, b'{"token":"simulated"}')
        models = [("tts", "voxcpm2"), ("flashhead", "flashhead-lite"), ("flashhead", "flashhead-pro")]
        for i in range(24):
            engine, alias = models[i % len(models)]
            db.create_worker(worker_id=f"archive_{i:02}", account_id=accounts[i % 4], requested_gpu="A100",
                             session_name=f"archive_{i:02}", created_at=now - 50000 - i, engine=engine, model_alias=alias)
        db.create_worker(worker_id="demo_ready", account_id=accounts[0], requested_gpu="T4", session_name="demo-ready",
                         max_concurrency=12, engine="laya", model_alias="laya")
        db.create_worker(worker_id="demo_hunt", account_id=accounts[1], requested_gpu="H100", session_name="demo-hunt",
                         engine="ssh", model_alias="ssh-dev", in_pool=False)
        db.update_worker_runtime_meta("demo_hunt", desired_state="hunting", last_phase="hunting", hunt_attempt=190,
                                      hunt_interval_seconds=600)
        svc = PanelServices(cfg, db=db, vault=vault)
        svc.runtime.mark_worker_ready_for_test("demo_ready")
        st = svc.runtime._states["demo_ready"]
        st.allocated_at = now - 4200
        st.actual_gpu = "NVIDIA T4"
        st.append_log("演示节点已就绪")
        svc.runtime.record_tunnel_telemetry("demo_ready", {
            "vram_used_mb": 9200, "vram_total_mb": 15360, "gpu_util_pct": 24, "temp_c": 49, "model_ready": True,
            "power_draw_w": 48, "power_limit_w": 70, "idle_status": {"keep_alive": False, "remaining_seconds": 521},
        })

        def snapshot(aid):
            sample = db.recent_samples(aid)[0]
            return {
                "account_id": aid, "account_label": db.get_account(aid).label, "ok": True, "sampled_at": sample.at,
                "balance": sample.balance, "rate": sample.rate, "assignments_count": sample.count,
                "instances": [], "samples": [], "stale": False,
                "gpu_options": [dict(GPU_HINTS[gpu], name=gpu, selectable=True) for gpu in ALLOWED_GPUS],
            }

        cli = Mock(wraps=subprocess)
        cli.run.side_effect = lambda *args, **kwargs: subprocess.CompletedProcess([], 1, "HTTP 503")
        cli.Popen.side_effect = AssertionError("Unexpected CLI deployment")
        with (
            patch.object(svc.colab, "fetch_snapshot", side_effect=snapshot),
            patch.object(svc.notifier, "send", side_effect=AssertionError("Unexpected external notification")),
            patch("colab_panel.runtime.subprocess", cli),
            socket.socket() as sock,
        ):
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(
                create_app(svc), host="127.0.0.1", port=port, access_log=False, log_level="error",
                timeout_graceful_shutdown=4,
            ))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 8
                while not server.started:
                    if not thread.is_alive() or time.monotonic() > deadline:
                        raise RuntimeError("Temporary server failed to start")
                    time.sleep(0.03)
                yield f"http://127.0.0.1:{port}/preview", svc
                cli.Popen.assert_not_called()
            finally:
                svc.runtime.checkpoint_for_reload()
                server.should_exit = True
                thread.join(8)
                # sqlite3 transaction contexts can leave cyclic cursor references on Windows.
                gc.collect()


def measure_latency(page, svc, count, output):
    # Server and browser observer share the test process's monotonic clock. Use
    # the deployed SSE cadence and change only a harmless display name.
    timings = []
    for index in range(count):
        name = f"sample-{index:04d}"
        start = time.perf_counter()
        svc.runtime.workflows.update("demo_ready", name, None)
        page.wait_for_function(
            'name => document.querySelector("#workersContainer").innerText.includes(name)', arg=name
        )
        timings.append((time.perf_counter() - start) * 1000)
    (output / "latency-ms.txt").write_text("".join(f"{t:.2f}\n" for t in timings), encoding="utf-8")
    timings.sort()
    p95 = timings[math.ceil(0.95 * count) - 1]
    print(f"{count} updates, P50 {timings[(count-1)//2]:.1f} ms, P95 {p95:.1f} ms, max {timings[-1]:.1f} ms",
          flush=True)
    assert p95 <= 2000, p95


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default=None, help="Installed browser channel, e.g. chrome")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--latency", type=int, nargs="?", const=100, default=0,
                        help="Additionally measure N server-side changes through the browser (default 100)")
    args = parser.parse_args()
    output = args.output or Path(tempfile.mkdtemp(prefix="panel-browser-review-"))
    output.mkdir(exist_ok=True, parents=True)
    print(f"Screenshots: {output.resolve()}", flush=True)
    # Project dependencies may be in the venv with Playwright available to its base interpreter.
    if sys.platform == "win32":
        sys.path.append(str(Path(sys.base_prefix) / "Lib" / "site-packages"))
    from playwright.sync_api import expect, sync_playwright

    errors = []
    with fixture() as (url, svc), sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, locale="zh-CN", reduced_motion="reduce")
        page.set_default_timeout(5000)
        page.on("pageerror", lambda err: errors.append(str(err)))
        expired = False

        def check_response(res):
            if expired and res.status == 401 and "/api/" in res.url:
                return  # Expected after deliberately removing this test session.
            if res.status >= 400 and any(p in res.url for p in ("/static/", "/api/")):
                errors.append(f"{res.status} {res.url}")

        page.on("response", check_response)
        dialogs = []

        def dialog(d):
            dialogs.append(d.message)
            if d.type == "prompt":
                d.accept("轻量分类")
            elif "启动 GPU" in d.message:
                d.dismiss()
            else:
                d.accept()

        page.on("dialog", dialog)

        def capture(label: str):
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=output / (label + ".png"), full_page=True, animations="disabled")
            width, actual = page.evaluate("[innerWidth, document.documentElement.scrollWidth]")
            if actual > width + 1:
                errors.append(f"{label}: horizontal overflow {actual} > {width}")

        def navigate(key):
            page.locator("#nav-" + key).click()
            expect(page.locator("#nav-" + key)).to_have_attribute("aria-current", "page")

        try:
            page.goto(url)
            page.locator("#authKeyInput").fill("local-fixture")
            page.locator("#authSubmitBtn").click()
            cards = page.locator("#workersContainer .worker-card")
            expect(cards).to_have_count(2)
            expect(page.locator("#historyToggle")).to_contain_text("24")
            # The SSH development machine has no inference endpoint.
            expect(page.locator("#modelCount")).to_contain_text("已登记 5 · 可调用 1")
            expect(page.locator("#liveStatus")).to_contain_text("实时连接")
            page.locator("#toast").wait_for(state="hidden")
            capture("home-1440")
            page.locator("#historyToggle").click()
            expect(cards).to_have_count(26)
            page.locator("#historyToggle").click()
            page.locator("#instanceSearch").fill("demo_ready")
            expect(cards).to_have_count(1)
            page.locator("#stopAllBtn").click()
            preview = page.locator(".ops-dialog")
            expect(preview).to_contain_text("停止 1 台 · 取消抢卡 1 个")
            expect(preview).to_contain_text("demo_hunt")
            page.keyboard.press("Escape")
            expect(preview).not_to_be_visible()
            cards.locator('[data-act="logs"]').click()
            expect(page.locator("#logText")).to_contain_text("演示节点")
            page.keyboard.press("Escape")
            expect(page.locator("#logDrawer")).not_to_be_visible()
            page.locator("#clearFilters").click()
            expect(cards).to_have_count(2)
            navigate("workflows")
            center = page.locator("#workflows")
            expect(center).to_contain_text("191")
            center.get_by_text("暂停", exact=True).click()
            expect(center.locator(".wf-status").first).to_have_text("已暂停")
            center.get_by_text("继续", exact=True).click()
            expect(center).to_contain_text("192")
            center.locator(".wf-manage summary").click()
            center.locator(".wf-manage select").select_option("demo_ready")
            center.locator(".wf-manage input").fill("分类服务")
            center.get_by_text("保存名称").click()
            expect(center.locator(".wf-manage select")).to_contain_text("分类服务")
            center.get_by_text("置顶", exact=True).click()
            expect(center.get_by_text("取消置顶")).to_be_visible()
            navigate("accounts")
            for label in ["演示账号 02", "演示账号 01"]:
                page.locator(".account-name").filter(has_text=label).click()
                expect(page.locator("#currentAccountTitle")).to_have_text(label)
            page.locator("#gpuPills button").filter(has_text="T4").click()
            templates = page.locator("#templates")
            picker = templates.get_by_label("选择部署模板")
            picker.select_option("preset:laya-vega-top")
            expect(page.locator("#maxConcInput")).to_have_value("12")
            templates.get_by_text("保存模板").click()
            expect(picker).to_have_value("saved:轻量分类")
            page.locator("#maxConcInput").evaluate("el => el.value='2'")
            picker.select_option("")
            picker.select_option("saved:轻量分类")
            expect(page.locator("#maxConcInput")).to_have_value("12")
            page.locator("#launchWorkerBtn").click()
            assert any("T4" in msg and "12" in msg and "演示账号" in msg for msg in dialogs), dialogs
            assert len(svc.db.list_workers()) == 26
            page.locator("#toast").wait_for(state="hidden")
            for width in [1440, 768, 390, 320]:
                page.set_viewport_size({"width": width, "height": 900})
                for key in ("accounts", "workflows", "home"):
                    navigate(key)
                    capture(f"{key}-{width}")
                expect(cards).to_have_count(2)
                expect(cards.first).to_contain_text("分类服务")
                if width == 390:
                    page.locator("#theme").select_option("dark")
                    capture("home-dark-390")
                    page.locator("#theme").select_option("light")
                    cards.first.locator('[data-act="logs"]').click()
                    expect(page.locator("#logDrawer")).to_be_visible()
                    page.locator("#closeLogs").click()
            if args.latency > 0:
                page.set_viewport_size({"width": 1440, "height": 900})
                measure_latency(page, svc, args.latency, output)
            navigate("accounts")
            picker.select_option("")
            picker.select_option("saved:轻量分类")
            requests = []
            page.on("request", lambda req: requests.append(req) if req.url.endswith("/hunt") else None)
            with page.expect_response("**/api/accounts/primary/hunt") as response:
                page.locator("#huntWorkerBtn").evaluate("btn => {btn.click(); btn.click();}")
            assert response.value.ok, response.value.text()
            expect(page.locator("#huntWorkerBtn")).to_be_enabled()
            assert len(requests) == 1 and requests[0].headers.get("x-deployment-id")
            assert len(svc.db.list_workers()) == 27
            # Drop a connection, observe the immediate polling fallback and a new live subscription.
            page.route("**/api/events", lambda route: route.abort(), times=1)
            with page.expect_response("**/api/workers?log_workers=*") as fallback:
                page.reload()
            assert fallback.value.ok
            expect(page.locator("#liveStatus")).to_contain_text("实时连接")
            navigate("accounts")
            picker.select_option("last")
            expect(page.locator("#maxConcInput")).to_have_value("12")
            expired = True
            page.context.clear_cookies()
            page.locator("#refreshBtn").click()
            expect(page.locator("#authGate")).to_be_visible()
            expect(cards).to_have_count(0)
            expect(page.locator("#accountList")).to_be_empty()
            expect(page.locator("#templates")).to_be_empty()
            expired = False
            page.locator("#authKeyInput").fill("local-fixture")
            page.locator("#authSubmitBtn").click()
            expect(page.locator("#liveStatus")).to_contain_text("实时连接")
            page.locator("#logoutBtn").click()
            expect(page.locator("#authGate")).to_be_visible()
            expect(page.locator("#workflows")).to_be_empty()
            expect(page.locator("#logText")).to_be_empty()
            assert not errors, errors
            print("Passed login, account changes, dashboard, filtering, stop preview, history, logs, pause/resume, "
                  "pin/rename, templates, confirmation, double submission, reconnect, expiry, themes, logout "
                  "and viewport checks.")
        except Exception:
            page.screenshot(path=output / "failure.png", full_page=True)
            print("Browser errors:", errors, flush=True)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
