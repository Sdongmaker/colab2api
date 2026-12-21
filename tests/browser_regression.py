"""Local browser acceptance. Run python -m tests.browser_regression --channel chrome.

Requires Playwright for Python and a local Chrome/Chromium installation. The panel
uses a disposable SQLite database, a fake CLI and synthetic account snapshots.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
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
        origin = url.rsplit("/", 1)[0]
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 1000},
            locale="zh-CN",
            reduced_motion="reduce",
            permissions=["clipboard-read", "clipboard-write"],
        )
        page = context.new_page()
        page.set_default_timeout(5000)
        expired = False
        expected_404 = False
        aborted_sse = False

        page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))

        def check_console(msg):
            if msg.type != "error":
                return
            if expired and "401" in msg.text:
                return
            if expected_404 and "404" in msg.text:
                return
            if aborted_sse and "ERR_FAILED" in msg.text:
                return
            errors.append(f"console.error: {msg.text}")

        page.on("console", check_console)

        def check_response(res):
            if expired and res.status == 401 and "/api/" in res.url:
                return  # Expected after deliberately removing this test session.
            if expected_404 and res.status == 404 and "/api/share/" in res.url:
                return  # Expected when verifying revoked share link stops polling.
            if res.status >= 400 and any(p in res.url for p in ("/static/", "/api/")):
                errors.append(f"{res.status} {res.url}")

        page.on("response", check_response)

        def unexpected_dialog(d):
            errors.append(f"unexpected native {d.type} dialog: {d.message}")
            d.dismiss()

        page.on("dialog", unexpected_dialog)

        def panel_dialog():
            return page.locator("dialog.panel-dialog[open]")

        def confirm_panel_dialog(button_text: str | None = None, *, expect_substrings: tuple[str, ...] = ()):
            dlg = panel_dialog()
            expect(dlg).to_be_visible()
            for sub in expect_substrings:
                expect(dlg).to_contain_text(sub)
            if button_text:
                dlg.locator("footer button").filter(has_text=button_text).click()
            else:
                dlg.locator("footer .btn-primary, footer .btn-danger").first.click()
            expect(dlg).to_have_count(0)

        def prompt_panel_dialog(value: str, button_text: str = "保存模板"):
            dlg = panel_dialog()
            expect(dlg).to_be_visible()
            dlg.locator("input.panel-prompt-input").fill(value)
            dlg.locator("footer button[type='submit']").filter(has_text=button_text).click()
            expect(dlg).to_have_count(0)

        def assert_touch_targets(label: str, selector: str):
            failures = page.evaluate(
                """sel => Array.from(document.querySelectorAll(sel))
                    .filter(el => {
                        const r = el.getBoundingClientRect();
                        const st = getComputedStyle(el);
                        return r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none';
                    })
                    .map(el => {
                        const r = el.getBoundingClientRect();
                        return { text: (el.textContent || '').trim().slice(0, 24), id: el.id, h: r.height };
                    })
                    .filter(item => item.h < 43.5)""",
                selector,
            )
            if failures:
                errors.append(f"{label} ({selector}) touch targets < 44px: {failures}")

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

            # Verify dark-mode .btn-pool.is-on vs off visual distinction on ready vs out-of-pool cards.
            page.locator("#theme").select_option("dark")
            pool_styles = page.evaluate(
                """() => {
                    const onBtn = document.querySelector('#workersContainer .btn-pool.is-on');
                    const offBtn = document.querySelector('#workersContainer .btn-pool:not(.is-on)');
                    if (!onBtn || !offBtn) return null;
                    const sOn = getComputedStyle(onBtn);
                    const sOff = getComputedStyle(offBtn);
                    return {
                        on: [sOn.backgroundColor, sOn.color, sOn.borderColor],
                        off: [sOff.backgroundColor, sOff.color, sOff.borderColor],
                    };
                }"""
            )
            assert pool_styles is not None, "Expected both .btn-pool.is-on and .btn-pool:not(.is-on)"
            assert pool_styles["on"] != pool_styles["off"], f"Dark-mode pool toggles indistinguishable: {pool_styles}"
            page.locator("#theme").select_option("light")

            # Verify Escape closes #leaseModal.
            page.locator('#workersContainer [data-worker-id="demo_ready"] [data-act="lease"]').click()
            expect(page.locator("#leaseModal")).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator("#leaseModal")).not_to_be_visible()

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
            confirm_panel_dialog("暂停任务", expect_substrings=("demo_hunt",))
            expect(center.locator(".wf-status").first).to_have_text("已暂停")
            center.get_by_text("继续", exact=True).click()
            confirm_panel_dialog("继续抢卡", expect_substrings=("demo_hunt",))
            expect(center).to_contain_text("192")
            center.locator(".wf-manage summary").click()
            center.locator(".wf-manage select").select_option("demo_ready")
            center.locator(".wf-manage input").fill("分类服务")
            center.get_by_text("保存名称").click()
            expect(center.locator(".wf-manage select")).to_contain_text("分类服务")
            center.get_by_text("置顶", exact=True).click()
            expect(center.get_by_text("取消置顶")).to_be_visible()

            navigate("accounts")
            # Verify Escape closes #oauthModal.
            page.locator("#openAddAccountBtn").click()
            expect(page.locator("#oauthModal")).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator("#oauthModal")).not_to_be_visible()

            # Verify keyboard selection on li.account-item (Enter & Space).
            acc2 = page.locator("li.account-item").filter(has_text="演示账号 02")
            acc2.focus()
            page.keyboard.press("Enter")
            expect(page.locator("#currentAccountTitle")).to_have_text("演示账号 02")
            acc1 = page.locator("li.account-item").filter(has_text="演示账号 01")
            acc1.focus()
            page.keyboard.press("Space")
            expect(page.locator("#currentAccountTitle")).to_have_text("演示账号 01")

            page.locator("#gpuPills button").filter(has_text="T4").click()
            templates = page.locator("#templates")
            picker = templates.get_by_label("选择部署模板")
            picker.select_option("preset:laya-vega-top")
            expect(page.locator("#maxConcInput")).to_have_value("12")
            templates.get_by_text("保存模板").click()
            prompt_panel_dialog("轻量分类", button_text="保存模板")
            expect(picker).to_have_value("saved:轻量分类")
            page.locator("#maxConcInput").evaluate("el => el.value='2'")
            picker.select_option("")
            picker.select_option("saved:轻量分类")
            expect(page.locator("#maxConcInput")).to_have_value("12")
            page.locator("#launchWorkerBtn").click()
            confirm_panel_dialog("取消", expect_substrings=("T4", "12", "演示账号"))
            assert len(svc.db.list_workers()) == 26
            page.locator("#toast").wait_for(state="hidden")

            # Verify Usage view single-point chart, unread badge, and mark-all-read flow.
            svc.db.set_setting(
                "usage_inbox",
                json.dumps(
                    [{"at": int(time.time()), "key": "low-primary", "text": "演示账号 01 余额偏低", "read": False}],
                    ensure_ascii=False,
                ),
            )
            navigate("usage")
            expect(page.locator("#cuChart svg")).to_be_visible()
            expect(page.locator("#usageUnreadBadge")).to_be_visible()
            expect(page.locator("#usageUnreadBadge")).to_have_text("1")
            page.locator("#usageRead").click()
            expect(page.locator("#usageUnreadBadge")).to_be_hidden()
            expect(page.locator("#usageRead")).to_be_disabled()

            for width in [1440, 768, 390, 320]:
                page.set_viewport_size({"width": width, "height": 900})
                for key in ("accounts", "workflows", "home"):
                    navigate(key)
                    capture(f"{key}-{width}")
                expect(cards).to_have_count(2)
                expect(cards.first).to_contain_text("分类服务")
                if width in (768, 390):
                    navigate("accounts")
                    assert_touch_targets(f"accounts-{width}", ".tab-btn")
                    navigate("gateway")
                    assert_touch_targets(f"gateway-{width}", ".seg-btn")
                    navigate("home")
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

            page.set_viewport_size({"width": 1440, "height": 900})
            navigate("accounts")
            picker.select_option("")
            picker.select_option("saved:轻量分类")
            requests = []
            page.on("request", lambda req: requests.append(req) if req.url.endswith("/hunt") else None)
            page.locator("#huntWorkerBtn").evaluate("btn => {btn.click(); btn.click();}")
            with page.expect_response("**/api/accounts/primary/hunt") as response:
                confirm_panel_dialog("开始抢卡", expect_substrings=("T4", "12"))
            assert response.value.ok, response.value.text()
            expect(page.locator("#huntWorkerBtn")).to_be_enabled()
            assert len(requests) == 1 and requests[0].headers.get("x-deployment-id")
            assert len(svc.db.list_workers()) == 27

            # Drop a connection, observe the immediate polling fallback and a new live subscription.
            aborted_sse = True
            page.route("**/api/events", lambda route: route.abort(), times=1)
            with page.expect_response("**/api/workers?log_workers=*") as fallback:
                page.reload()
            assert fallback.value.ok
            expect(page.locator("#liveStatus")).to_contain_text("实时连接")
            aborted_sse = False
            navigate("accounts")
            picker.select_option("last")
            expect(page.locator("#maxConcInput")).to_have_value("12")

            # Verify /s/{token} standalone share page: Chinese phase, copy button, zero leakage, and 404 stops polling.
            share_token = "share-demo-token-0123456789abcdef"
            svc.db.create_lease(
                lease_id="lease_share_demo",
                worker_id="demo_ready",
                assignee_name="测试成员",
                lease_type="api",
                exclusive=False,
                api_key_prefix="sk-share-demo...",
                view_token_hash=hashlib.sha256(share_token.encode()).hexdigest(),
                expires_at=int(time.time()) + 7200,
                allow_stop=False,
            )
            share_page = context.new_page()
            share_page.set_default_timeout(5000)
            share_page.on("pageerror", lambda err: errors.append(f"share pageerror: {err}"))
            share_page.on("console", check_console)
            share_page.on("response", check_response)
            try:
                share_page.goto(f"{origin}/s/{share_token}")
                expect(share_page.locator("#phasePill")).to_have_text("在线就绪")
                expect(share_page.locator("#connBox")).to_contain_text("/v1")
                expect(share_page.locator("#copyConnBtn")).to_be_visible()
                share_page.locator("#copyConnBtn").click()
                expect(share_page.locator("#copyStatus")).to_contain_text("已复制")
                share_body = share_page.locator("body").inner_text()
                assert "演示账号" not in share_body and "primary" not in share_body
                # Revoke lease and confirm HTTP 404 marks page expired and halts polling.
                svc.db.revoke_lease("lease_share_demo")
                expected_404 = True
                share_fetches = []
                share_page.on(
                    "request",
                    lambda req: share_fetches.append(req.url) if "/api/share/" in req.url else None,
                )
                share_page.reload()
                expect(share_page.locator("#phasePill")).to_have_text("已失效")
                expect(share_page.locator("#subInfo")).to_contain_text("已停止自动刷新")
                poll_state = share_page.evaluate("() => ({ ended: permanentlyEnded, timer: pollTimer })")
                assert poll_state["ended"] is True and poll_state["timer"] is None, poll_state
                assert len(share_fetches) == 1, share_fetches
            finally:
                expected_404 = False
                share_page.close()

            # Verify Playground 401 redirect opens #authGate cleanly.
            navigate("playground")
            expect(page.locator('[data-pg="model"]')).to_be_visible()
            expect(page.locator('[data-pg="coverage"]')).not_to_be_empty()
            expired = True
            page.context.clear_cookies()
            page.locator('[data-pg="refresh"]').click()
            expect(page.locator("#authGate")).to_be_visible()
            expect(page.locator("#authError")).to_contain_text("过期")
            expired = False
            page.locator("#authKeyInput").fill("local-fixture")
            page.locator("#authSubmitBtn").click()
            expect(page.locator("#liveStatus")).to_contain_text("实时连接")

            # Verify general session expiry clears state and logout clears all views.
            navigate("accounts")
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
            print(
                "Passed login, account changes, keyboard a11y, modals Escape, dark-mode contrast, dashboard, "
                "filtering, stop preview, history, logs, pause/resume, pin/rename, templates, confirmation, "
                "double submission, usage chart/badge, share page, playground 401, reconnect, expiry, themes, "
                "logout and viewport/touch-target checks."
            )
        except Exception:
            page.screenshot(path=output / "failure.png", full_page=True)
            print("Browser errors:", errors, flush=True)
            raise
        finally:
            context.close()
            browser.close()


if __name__ == "__main__":
    main()
