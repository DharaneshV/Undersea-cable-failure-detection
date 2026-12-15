"""Evaluate raw optical testbed telemetry without synthetic fault injection."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from config import SEQ_LEN
from incidents import IncidentTracker
from model import CableFaultDetector
from optical import PHASE_START, optical_trace, power_replay


def summarize(parts):
    truth, alarms = [], []
    events = hits = false_starts = starts = 0
    seconds = 0
    for frame, mask, notifications in parts:
        labels = frame.label.to_numpy(dtype=bool)
        seconds += int(frame.timestamp.iloc[-1] - frame.timestamp.iloc[0])
        truth.extend(labels)
        alarms.extend(mask)
        starts += int(notifications.sum())
        false_starts += int((notifications & ~labels).sum())
        # A persistent alarm that predates the event cannot detect it again.
        boundaries = np.diff(np.r_[0, labels.astype(int), 0])
        for start, end in zip(np.where(boundaries == 1)[0], np.where(boundaries == -1)[0]):
            events += 1
            hits += int(notifications[start:end].any())
    return {
        "samples": len(truth), "observed_seconds": seconds,
        "precision": float(precision_score(truth, alarms, zero_division=0)),
        "recall": float(recall_score(truth, alarms, zero_division=0)),
        "incidents": starts, "false_starts": false_starts,
        "false_starts_per_hour": false_starts * 3600 / seconds,
        "events": events, "events_with_new_alert": hits,
    }


def incident_starts(mask, critical):
    tracker = IncidentTracker()
    return np.array([tracker.update("optical" if alarm else None, critical=urgent)
                     for alarm, urgent in zip(mask, critical)])


def benchmark(detector, trace, boundary):
    test, reference, limit = power_replay(trace, boundary)
    output = {"model": [], "power_drop": [], "confirmed_power_drop": []}
    for _, segment in test.groupby(test.timestamp.diff().gt(30).cumsum()):
        if len(segment) <= SEQ_LEN + 1:
            continue
        frame = segment.iloc[SEQ_LEN:]
        scores = detector.predict(segment).anomaly_score.iloc[SEQ_LEN:].to_numpy()
        mask = scores > detector.threshold
        output["model"].append((frame, mask, incident_starts(mask, scores > 0.7)))
        drop = frame.optical_power.to_numpy() <= reference - 6.0
        starts = drop & ~np.r_[False, drop[:-1]]
        output["power_drop"].append((frame, drop, starts))
        low = frame.anomaly_score.to_numpy() > 0.5
        confirmed = low & np.r_[False, low[:-1]]
        output["confirmed_power_drop"].append(
            (frame, confirmed, incident_starts(low, np.zeros_like(low)))
        )
    return {"reference_dbm": reference, "reference_rows": int((trace.timestamp < boundary).sum()),
            "test_start": boundary, "power_limit_dbm": limit,
            **{name: summarize(parts) for name, parts in output.items()}}


def main():
    detector = CableFaultDetector()
    detector.load()
    if detector.electrical_only:
        raise ValueError("Optical validation requires the multimodal detector")
    report = {"model_threshold": detector.threshold}
    for filename, boundary in PHASE_START.items():
        path = Path("datasets") / filename
        kind = filename.split("_")[1].removesuffix("Failure")
        trace = optical_trace(pd.read_csv(path))
        result = benchmark(detector, trace, boundary)
        result["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report[kind] = result
        print(kind, result, flush=True)
    destination = Path("evaluation_plots/optical_metrics.json")
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
