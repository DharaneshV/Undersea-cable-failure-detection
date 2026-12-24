import numpy as np
import pandas as pd
import pytest

from benchmarks.optical import benchmark, summarize, track_alerts
from benchmarks.field import replay_stream
from config import SEQ_LEN


def test_persistent_alarm_and_new_alert_use_observation_times():
    frame = pd.DataFrame({
        "timestamp": [0, 3, 6, 10, 13, 17, 20, 26, 30],
        "label":     [0, 0, 1,  1,  0,  0,  1,  1,  0],
    })
    mask = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0], dtype=bool)
    scores, events = summarize([(frame, mask, *track_alerts(mask), False)])
    assert events[0]["active_before_start"]
    assert events[0]["first_alert_unix_s"] is None
    assert events[1]["first_alert_unix_s"] == 26
    assert scores["events_with_new_alert"] == scores["misses"] == 1
    assert scores["median_delay_s"] == scores["p90_delay_s"] == 6
    assert scores["healthy_seconds"] == 13
    assert scores["false_starts_per_healthy_hour"] == pytest.approx(3600 / 13)


def test_gap_resets_warmup_and_excludes_unknown_onset_from_delay():
    class CriticalDetector:
        threshold = 0.3

        def predict(self, data):
            assert "label" not in data
            return data.assign(anomaly_score=1.0)

    times = np.r_[np.arange(SEQ_LEN + 2), 1000 + np.arange(SEQ_LEN + 2)]
    trace = pd.DataFrame({"timestamp": times, "optical_power": -20.0,
                          "label": (times >= 1000).astype(int)})
    rows = []
    result = benchmark(CriticalDetector(), trace, SEQ_LEN, event_rows=rows)
    model = result["model"]
    assert model["samples"] == 4
    assert model["observed_seconds"] == 2
    assert model["healthy_seconds"] == 1
    assert model["incidents"] == 2
    assert model["median_delay_s"] is None
    assert rows[0]["onset_before_scoring"]
    assert rows[0]["first_alert_unix_s"] == 1000 + SEQ_LEN


def test_field_confirmation_cannot_bridge_missing_hour():
    times = pd.date_range("2024-01-01", periods=SEQ_LEN + 4, freq="h")
    stream = pd.DataFrame({"time": times.delete(SEQ_LEN + 1),
                           "value": [-20.0] * SEQ_LEN + [-30.0] * 3})
    assert replay_stream(stream.iloc[:-1])["alerts"] == 0
    result = replay_stream(stream)
    assert result["observed_hours"] == 1
    assert result["alerts"] == 1
    assert result["alerts_per_day"] == 24
