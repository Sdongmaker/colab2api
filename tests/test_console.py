"""Read-only live updates, CU sampling and opt-in alerts."""
import asyncio
import hashlib
import hmac
import json
import re
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from colab_panel.app import PanelAuthManager, PanelServices, create_app
from colab_panel.config import AppConfig
from colab_panel.db import SampleRecord
from colab_panel.insights import Insights, Preferences, timeline
from colab_panel.live import PanelEvents, changes
from colab_panel.storage import CredentialVault
from tests.test_panel import MemorySecretStore


@pytest.fixture()
def panel(tmp_path: Path):
    cfg = AppConfig(data_root=tmp_path, access_key="console-test", use_wsl=False, gateway_port=0)
    svc = PanelServices(cfg, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    svc.db.upsert_account("primary", "Test", "a" * 24)
    svc.db.create_worker(worker_id="test", account_id="primary", session_name="test", requested_gpu="A100")
    svc.runtime.mark_worker_ready_for_test("test")
    svc.runtime._states["test"].append_log("private diagnostic")
    return svc


def test_feed_filters_sensitive_data_and_requires_auth(panel):
    app = create_app(panel)
    with TestClient(app) as client:
        for path in ("events", "usage", "quality", "state"):
            assert client.get("/api/" + path).status_code == 401
        client.headers["X-Panel-Key"] = "console-test"
        assert client.get("/api/state?log_workers=").json()["workers"][0]["logs"] == []
        state = client.get("/api/state").json()
        assert "private diagnostic" in state["workers"][0]["logs"][-1]
        live = app.state.events.snapshot()
        assert live["workers"][0]["phase"] == "ready"
        assert live["model_availability"] == state["model_availability"]
        for key in ["private diagnostic", "reply_preview", "key_masked", "proxy_masked", "new_api_url", "subject"]:
            assert key not in json.dumps(live)


def test_console_assets_are_versioned(panel):
    with TestClient(create_app(panel)) as client:
        for path in ("/", "/classic", "/preview"):
            html = client.get(path).text
            resources = re.findall(r'"/static/([^"]+)"', html)
            assert len(resources) >= 10
            for asset in resources:
                name, digest = asset.split("?v=")
                result = client.get("/static/" + name)
                assert result.status_code == 200
                assert hashlib.sha256(result.content).hexdigest()[:10] == digest


def test_same_second_logins_distinct_legacy_signature_still_works():
    auth = PanelAuthManager("secret")
    a = auth.issue_cookie_value(now=1)
    assert a != auth.issue_cookie_value(now=1)
    assert auth.verify_cookie_value(a, now=10)
    assert not auth.verify_cookie_value(a, now=99999999)
    exp = a.split(".")[0]
    legacy = hmac.new(auth._signing_key, exp.encode(), hashlib.sha256).hexdigest()
    assert auth.verify_cookie_value(exp + "." + legacy, now=10)
    assert not auth.verify_cookie_value(exp + ".other." + legacy, now=10)


def test_five_subscribers_share_collection_and_stop_on_expiry():
    async def test():
        valid = True
        counter = 0

        def snapshot():
            nonlocal counter
            counter += 1
            return {"workers": [{"id": "a", "value": counter}]}

        hub = PanelEvents(snapshot, interval=0.02)
        streams = [hub.messages(lambda: valid) for _ in range(5)]
        first = await asyncio.gather(*(anext(s) for s in streams))
        assert len(set(first)) == 1 and '"kind":"snapshot"' in first[0]
        assert counter == 1
        for _ in range(6):
            assert '"kind":"delta"' in await anext(streams[0])
        assert '"kind":"snapshot"' in await anext(streams[1])
        valid = False
        with pytest.raises(StopAsyncIteration):
            await anext(streams[0])
        for stream in streams:
            await stream.aclose()
        await asyncio.sleep(0.04)
        assert not hub.listeners and hub.producer.done()

    asyncio.run(asyncio.wait_for(test(), timeout=5))
    assert changes({"workers": [{"id": "b"}]}, {"workers": []}) == {"workers": [], "removed_workers": ["b"]}


def test_timeline_separates_topups_missing_samples_and_midnight():
    rows = [SampleRecord(at=at, balance=n, rate=1, count=1) for at, n in
            [(90000, 1), (86490, 12), (86410, 8), (86390, 10)]]
    result = timeline(rows, 1)
    assert result["gaps"] == result["refills"] == 1
    assert result["spent"] == 2
    assert result["points"][-1]["gap"]


def test_usage_preferences_and_dedup_across_restart(panel):
    panel.notifier.send = Mock()
    now = int(time.time())
    panel.db.record_sample("primary", 8, 4, 1, at=now)
    with TestClient(create_app(panel), headers={"X-Panel-Key": "console-test"}) as client:
        assert client.get("/api/usage").json()["preferences"]["interval"] == 0
        assert client.put("/api/usage", json={"interval": -1}).status_code == 422
        settings = {"low_balance": 10, "quiet_minutes": 5, "high_rate": 3}
        assert client.put("/api/usage", json=settings).status_code == 200
        for at in [now, now + 299]:
            insight = Insights(panel)
            insight.evaluate(at, insight.preferences())
        payload = client.get("/api/usage?account_id=primary").json()
        assert len(payload["inbox"]) == 2
        assert payload["points"][0]["balance"] == 8
        assert client.post("/api/usage/read").status_code == 200
        assert all(x["read"] for x in Insights(panel).inbox())
        panel.notifier.send.assert_not_called()
        insight.evaluate(now + 300, Preferences(**settings, bark=True))
        panel.notifier.send.assert_called_once()


def test_refresh_merges_bursts_and_isolates_failures(panel):
    panel.db.upsert_account("b" * 24, "Other", "b" * 24)

    def fetch(aid):
        if aid == "primary":
            raise RuntimeError("private diagnostic")
        return {"ok": True, "account_id": aid}

    panel.colab.fetch_snapshot = Mock(side_effect=fetch)
    with TestClient(create_app(panel), headers={"X-Panel-Key": "console-test"}) as client:
        for _ in range(2):
            snaps = client.post("/api/accounts/refresh-all").json()["snapshots"]
            assert not snaps["primary"]["ok"] and snaps["b" * 24]["ok"]
            assert "private diagnostic" not in json.dumps(snaps)
        assert panel.colab.fetch_snapshot.call_count == 2



def test_rollout_switches_are_independent(panel):
    with TestClient(create_app(panel)) as client:
        classic = panel.config.data_root / "console-classic"
        classic.touch()
        assert 'data-classic="true"' in client.get("/").text
        assert 'data-classic="true"' not in client.get("/preview").text
        (panel.config.data_root / "console-polling").touch()
        classic.unlink()
        assert 'data-polling="true"' in client.get("/").text
        assert 'data-classic="true"' not in client.get("/").text
