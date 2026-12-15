import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
from config import SEQ_LEN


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
