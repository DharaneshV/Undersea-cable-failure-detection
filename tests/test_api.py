"""
Tests for api.py - validates FastAPI endpoints.

The detector is mocked at module level so these tests pass in CI even when
the saved model weights cannot be loaded (e.g., cross-platform TF serialisation
differences between Windows and Linux builds).
"""

import pytest
import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
from config import SEQ_LEN, FEATURES


# ── Fake detector ─────────────────────────────────────────────────────────────
def _make_fake_detector():
    """Return a MagicMock that mimics CableFaultDetector well enough for API tests."""
    import numpy as np
    import pandas as pd

    det = MagicMock()
    det.threshold = 0.15

    def fake_predict(df):
        n = len(df)
        result = df.copy()
        result["anomaly_score"] = np.zeros(n)
        result["recon_error"] = np.zeros(n)
        result["fault_diagnosis"] = "Normal"
        result["cable_distance_norm"] = np.zeros(n)
        for feat in FEATURES:
            result[f"err_{feat}"] = np.zeros(n)
        # First SEQ_LEN-1 rows have NaN scores (warm-up window)
        result.loc[:SEQ_LEN - 2, "anomaly_score"] = float("nan")
        return result

    det.predict.side_effect = fake_predict
    return det


@pytest.fixture(scope="module")
def fake_detector():
    return _make_fake_detector()


@pytest.fixture(autouse=True)
def patch_detector(fake_detector):
    """Patch get_detector() for every test so no real model weights are needed."""
    with patch("api.get_detector", return_value=fake_detector):
        yield


@pytest.fixture
def client():
    from api import app
    return TestClient(app)


class TestEndpoints:
    """Verify API endpoints respond correctly."""

    def test_status_endpoint(self, client):
        response = client.get("/status")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "online"
        assert "threshold" in data

    def test_model_info_endpoint(self, client):
        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert "model_type" in data
        assert "threshold" in data
        assert "features" in data
        assert "sequence_length" in data

    def test_datasets_endpoint(self, client):
        response = client.get("/datasets")
        assert response.status_code == 200
        data = response.json()
        assert "datasets" in data

    def test_predict_single_valid_reading(self, client):
        reading = dict(voltage=220, current=5, temperature=18, vibration=0)
        assert client.post("/predict/single", json=reading).status_code == 400
        assert client.post("/predict/batch", json={"readings": [reading] * SEQ_LEN}).status_code == 400
        payload = {**reading, "history": [reading] * SEQ_LEN}
        assert client.post("/predict/single", json=payload).status_code == 200

    def test_predict_single_out_of_range(self, client):
        payload = {
            "voltage": 1000.0,
            "current": 50.0,
            "temperature": 200.0,
            "vibration": 5.0,
            "acoustic_strain": 0.0,
            "optical_osnr": 20.0,
            "optical_ber": 0.0,
            "optical_power": 0.0,
            "cable_distance_norm": 0.0
        }
        response = client.post("/predict/single", json=payload)
        assert response.status_code == 422

    def test_predict_batch_min_samples(self, client):
        readings = [
            {"voltage": 220.0, "current": 5.0, "temperature": 18.0, "vibration": 0.05, 
             "acoustic_strain": 0.0, "optical_osnr": 20.0, "optical_ber": 0.0, 
             "optical_power": 0.0, "cable_distance_norm": 0.0}
            for _ in range(10)
        ]
        payload = {"readings": readings}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 400


class TestReportGeneration:
    """Verify report endpoints."""

    def test_generate_report_pdf(self, client):
        payload = {
            "fault_log": [
                {
                    "timestamp": "2025-01-01 12:00:00",
                    "fault_type": "cable_cut",
                    "severity": "High",
                    "estimated_distance_m": 125.5,
                }
            ],
            "metadata": {"source": "test"},
            "format": "pdf",
        }
        response = client.post("/report/generate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "report_id" in data
        assert data["format"] == "pdf"

    def test_generate_report_csv(self, client):
        payload = {
            "fault_log": [],
            "metadata": {},
            "format": "csv",
        }
        response = client.post("/report/generate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "report_id" in data
        assert data["format"] == "csv"

    def test_download_nonexistent_report(self, client):
        response = client.get("/report/download/does-not-exist")
        assert response.status_code == 404

    def test_download_valid_report(self, client):
        payload = {
            "fault_log": [],
            "metadata": {},
            "format": "csv",
        }
        gen_response = client.post("/report/generate", json=payload)
        report_id = gen_response.json()["report_id"]
        
        download_response = client.get(f"/report/download/{report_id}")
        assert download_response.status_code == 200
