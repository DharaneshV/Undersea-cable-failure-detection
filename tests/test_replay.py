import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
from config import SEQ_LEN
from incidents import IncidentTracker
from optical import PHASE_START, optical_trace, power_replay


@pytest.mark.parametrize("filename,fields,expected", [
    ("short_12.5km.csv", {}, 12_500),
    ("local_350m.csv", {}, 350),
    ("synthetic_cable_50k.csv", {}, None),
    ("demo_240km.csv", {"cable_length_m": [730]}, 730),
    ("demo.csv", {"cable_length_km": [0.25]}, 250),
    ("demo.csv", {"cable_length_m": [-1]}, None),
    ("azure_pdm.csv", {}, 500),
])
def test_recording_length(filename, fields, expected):
    assert api.route_metadata(filename, pd.DataFrame(fields))["length_m"] == expected


@pytest.mark.integration
def test_checkpoint_replay_matches_rest(tmp_path, monkeypatch):
    name = "showcase_electrical_3min.csv"
    sample = pd.read_csv(f"datasets/{name}", nrows=SEQ_LEN + 2)
    readings = sample.to_dict("records")
    detector = api.CableFaultDetector()
    detector.load("checkpoints")
    monkeypatch.setattr(api, "_detector", detector)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datasets").mkdir()
    sample.to_csv(f"datasets/{name}", index=False)
    with TestClient(api.app) as client:
        batch = client.post("/predict/batch", json={"readings": readings})
        assert batch.status_code == 200, batch.text
        predictions = batch.json()["predictions"]
        assert len(predictions) == 2
        single = client.post("/predict/single", json={
            **readings[-1], "history": readings[1:-1]
        }).json()
        assert single["anomaly_score"] == pytest.approx(predictions[-1]["anomaly_score"], abs=1e-5)
        with client.websocket_connect(f"/ws/stream?dataset={name}&speed=Max") as ws:
            for prediction in predictions:
                frame = ws.receive_json()
                assert frame["cable_length"] == 3_800_000
                assert frame["index"] == prediction["index"]
                assert frame["is_fault"] == prediction["is_anomaly"]
                assert frame["anomaly_score"] == pytest.approx(prediction["anomaly_score"])
            assert ws.receive_json() == {"done": True}


def test_fast_replay_keeps_events_between_frames(tmp_path, monkeypatch):
    class Detector:
        threshold = 0.6

        def predict(self, df):
            df["anomaly_score"] = 0.4
            df.loc[61, "anomaly_score"] = 0.8
            return df

    monkeypatch.setattr(api, "_detector", Detector())
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datasets").mkdir()
    row = dict(voltage=220, current=5, temperature=18, vibration=0)
    pd.DataFrame([row] * 65).to_csv("datasets/test.csv", index=False)
    with TestClient(api.app).websocket_connect("/ws/stream?dataset=test.csv&speed=Max") as ws:
        assert not ws.receive_json()["is_fault"]
        event = ws.receive_json()["new_fault"]
        assert event["_idx"] == 61
        assert event["estimated_distance_m"] is None
        assert event["location_source"] == "unavailable"
        api.ReportGenerator.generate_pdf([event], {}, str(tmp_path / "event.pdf"))


def test_incident_requires_confirmation_and_recovery():
    tracker = IncidentTracker()
    sequence = ["cut", None, "cut", "cut"] + ["cut"] * 150
    sequence += [None, "cut", "shunt", "cut", None, None, "cut", "cut"]
    assert [i for i, value in enumerate(sequence) if tracker.update(value)] == [3, 161]


def test_replay_revises_early_diagnosis_and_keeps_sustained_changes(tmp_path, monkeypatch):
    class Detector:
        threshold = 0.3

        def predict(self, df):
            df["anomaly_score"] = 0.55
            df["fault_diagnosis"] = "shunt"
            df.loc[70:149, "fault_diagnosis"] = "degradation"
            return df

    monkeypatch.setattr(api, "_detector", Detector())
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datasets").mkdir()
    row = dict(voltage=220, current=5, temperature=18, vibration=0)
    pd.DataFrame([row] * 300).to_csv("datasets/test.csv", index=False)
    with TestClient(api.app).websocket_connect("/ws/stream?dataset=test.csv&speed=Max") as ws:
        events = []
        while True:
            frame = ws.receive_json()
            if frame.get("done"):
                break
            for field in ("new_fault", "updated_fault"):
                if frame[field]:
                    events.append((field, frame[field]["_idx"], frame[field]["fault_type"]))
        assert events == [
            ("new_fault", 61, "shunt"),
            ("updated_fault", 61, "degradation"),
            ("new_fault", 152, "shunt"),
        ]


@pytest.mark.parametrize("name", PHASE_START)
def test_optical_replay_uses_power_without_labels(name, monkeypatch):
    assert api.get_datasets()["routes"][name] == {"length_m": 240_000, "source": "testbed"}
    trace = optical_trace(pd.read_csv(f"datasets/{name}"))
    frame, _, limit = power_replay(trace.drop(columns="label"), PHASE_START[name])
    monkeypatch.setattr(api, "get_detector", lambda: pytest.fail("Unexpected ML inference"))
    with TestClient(api.app).websocket_connect(f"/ws/stream?dataset={name}&speed=Max") as ws:
        starts = []
        while True:
            data = ws.receive_json()
            if data.get("done"):
                break
            assert data["cable_length"] == 240_000
            assert data["power_limit_dbm"] == limit
            if data["new_fault"]:
                starts.append(data["index"])
                assert data["new_fault"]["estimated_distance_m"] is None
    low = frame.optical_power.iloc[SEQ_LEN:] < limit
    expected = low & low.shift(1, fill_value=False) & ~low.shift(2, fill_value=False)
    assert starts == expected[expected].index.tolist()
    assert starts
