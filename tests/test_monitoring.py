import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

import api
import monitoring


class Detector:
    threshold = 0.3
    electrical_only = False

    def predict(self, frame):
        assert len(frame) == 61
        frame["anomaly_score"] = (frame.voltage < 100) * 0.6
        frame["fault_diagnosis"] = "Cut"
        frame["recon_error"] = 0.1
        return frame


def reading(i, voltage=220):
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=i)
    return dict(timestamp=stamp.isoformat(), voltage=voltage, current=5, temperature=18, vibration=0)


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    if os.getenv("TEST_DATABASE_URL"):
        monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    monkeypatch.setattr(api, "_detector", Detector())
    with TestClient(api.app) as client:
        yield client
    monitoring.database().dispose()
    monitoring._engine.cache_clear()


def test_history_recovery_and_subscription(client):
    cable = uuid4().hex
    url = f"/live/{cable}/readings"
    for i in range(61):
        frame = client.post(url, json=reading(i, 5)).json()
        assert frame["warming_up"] == 60 - i
    monitoring.database().dispose()
    monitoring._engine.cache_clear()
    with client.websocket_connect(f"/ws/live/{cable}") as ws:
        assert len(ws.receive_json()["snapshot"]["readings"]) == 61
        incident = client.post(url, json=reading(61, 5)).json()["new_fault"]
        assert ws.receive_json()["new_fault"] == incident
        assert incident["status"] == "open"
        assert client.post(url, json=reading(61, 5)).json()["new_fault"] == incident
        assert client.post(url, json=reading(61)).status_code == 409
        client.post(url, json=reading(62))
        client.post(url, json=reading(63))
        assert ws.receive_json()["index"] == 63
        assert ws.receive_json()["closed_fault"]["status"] == "resolved"
    history = client.get(f"/live/{cable}/history").json()
    assert len(history["readings"]) == 64
    assert [event["status"] for event in history["incidents"]] == ["resolved"]
    assert client.post(url, json=reading(120)).json()["warming_up"] == 60
    assert client.get(f"/live/{cable}/history?limit=1&before=64").json()["readings"][0]["index"] == 63


def test_concurrent_retry_isolated_by_cable(client):
    url = f"/live/{uuid4().hex}/readings"
    with ThreadPoolExecutor(4) as pool:
        frames = list(pool.map(lambda _: client.post(url, json=reading(0)).json(), range(4)))
    assert [frame["index"] for frame in frames] == [1] * 4
    assert client.post(f"/live/{uuid4().hex}/readings", json=reading(0)).json()["index"] == 1


def test_archived_report_survives_restart(client, tmp_path):
    result = client.post("/report/generate", json={"fault_log": [], "format": "csv"}).json()
    report_id = result["report_id"]
    (tmp_path / "generated_reports" / f"report_{report_id}.csv").unlink()
    monitoring.database().dispose()
    monitoring._engine.cache_clear()
    assert report_id in {r["id"] for r in client.get("/reports").json()}
    assert b"timestamp" in client.get(f"/report/download/{report_id}").content
