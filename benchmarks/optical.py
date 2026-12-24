"""Evaluate optical testbed telemetry at both sample and incident level."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from config import SEQ_LEN
from incidents import IncidentTracker
from optical import PHASE_START, optical_trace, power_replay


COMPARISON = ("model", "confirmed_power_drop")


def track_alerts(mask, critical=None):
    """Record both incident openings and the state before each observation."""
    tracker = IncidentTracker()
    starts = np.zeros(len(mask), dtype=bool)
    active_before = np.zeros(len(mask), dtype=bool)
    for i, alarm in enumerate(mask):
        active_before[i] = tracker.active is not None
        urgent = critical is not None and critical[i]
        starts[i] = tracker.update("optical" if alarm else None, critical=urgent)
    return starts, active_before


def fault_events(frame, notifications, active_before, continuing):
    """Score each labeled run once, even if several alerts open within it."""
    labels = frame.label.to_numpy(dtype=int)
    times = frame.timestamp.to_numpy(dtype=np.int64)
    boundaries = np.diff(np.r_[0, labels, 0])
    for start, end in zip(np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1)):
        offsets = np.flatnonzero(notifications[start:end])
        first = int(times[start + offsets[0]]) if offsets.size else None
        censored = bool(start == 0 and continuing)
        yield {
            "start_unix_s": int(times[start]),
            "last_fault_unix_s": int(times[end - 1]),
            "first_alert_unix_s": first,
            "active_before_start": bool(active_before[start]),
            "onset_before_scoring": censored,
            "delay_s": int(first - times[start]) if first is not None and not censored else None,
        }


def summarize(parts):
    truth, alarms, events = [], [], []
    false_starts = starts = seconds = healthy_seconds = 0
    for frame, mask, notifications, active_before, continuing in parts:
        labels = frame.label.to_numpy(dtype=bool)
        # Hold each label until the next observation within the scored segment.
        intervals = np.diff(frame.timestamp.to_numpy(dtype=np.int64))
        seconds += int(intervals.sum())
        healthy_seconds += int(intervals[~labels[:-1]].sum())
        truth.extend(labels)
        alarms.extend(mask)
        starts += int(notifications.sum())
        false_starts += int((notifications & ~labels).sum())
        events.extend(fault_events(frame, notifications, active_before, continuing))
    if not truth:
        raise ValueError("No continuous segment has enough readings after warm-up")
    hits = sum(event["first_alert_unix_s"] is not None for event in events)
    delays = [event["delay_s"] for event in events if event["delay_s"] is not None]
    metrics = {
        "samples": len(truth), "observed_seconds": seconds,
        "precision": float(precision_score(truth, alarms, zero_division=0)),
        "recall": float(recall_score(truth, alarms, zero_division=0)),
        "incidents": starts, "false_starts": false_starts,
        "false_starts_per_hour": false_starts * 3600 / seconds if seconds else None,
        "healthy_seconds": healthy_seconds,
        "false_starts_per_healthy_hour": false_starts * 3600 / healthy_seconds if healthy_seconds else None,
        "events": len(events), "events_with_new_alert": hits, "misses": len(events) - hits,
        "already_active": sum(event["active_before_start"] for event in events),
        "timed_events": len(delays),
        "median_delay_s": float(np.median(delays)) if delays else None,
        "p90_delay_s": float(np.percentile(delays, 90)) if delays else None,
    }
    return metrics, events


def benchmark(detector, trace, boundary, *, event_rows=None):
    test, reference, limit = power_replay(trace, boundary)
    output = {"model": [], "power_drop": [], "confirmed_power_drop": []}
    for _, segment in test.groupby(test.timestamp.diff().gt(30).cumsum()):
        if len(segment) <= SEQ_LEN:
            continue
        frame = segment.iloc[SEQ_LEN:]
        continuing = bool(segment.label.iloc[SEQ_LEN - 1])
        prediction = detector.predict(segment.drop(columns="label"))
        scores = prediction.anomaly_score.iloc[SEQ_LEN:].to_numpy()
        mask = scores > detector.threshold
        output["model"].append((frame, mask, *track_alerts(mask, scores > 0.7), continuing))

        drop = frame.optical_power.to_numpy() <= reference - 6.0
        previous = np.r_[False, drop[:-1]]
        output["power_drop"].append((frame, drop, drop & ~previous, previous, continuing))

        low = frame.anomaly_score.to_numpy() > 0.5
        confirmed = low & np.r_[False, low[:-1]]
        output["confirmed_power_drop"].append((frame, confirmed, *track_alerts(low), continuing))

    metrics = {}
    for name, parts in output.items():
        metrics[name], events = summarize(parts)
        if event_rows is not None and name in COMPARISON:
            event_rows.extend({"detector": name, **event} for event in events)
    return {"reference_dbm": reference, "reference_rows": int((trace.timestamp < boundary).sum()),
            "test_start": boundary, "power_limit_dbm": limit, **metrics}


def main():
    from model import CableFaultDetector

    detector = CableFaultDetector()
    detector.load()
    if detector.electrical_only:
        raise ValueError("Optical validation requires the multimodal detector")
    report = {"model_threshold": detector.threshold}
    events, comparison = [], []
    for filename, boundary in PHASE_START.items():
        path = Path("datasets") / filename
        kind = filename.split("_")[1].removesuffix("Failure")
        trace = optical_trace(pd.read_csv(path))
        rows = []
        result = benchmark(detector, trace, boundary, event_rows=rows)
        events.extend({"recording": kind, **row} for row in rows)
        for name in COMPARISON:
            comparison.append({"recording": kind, "detector": name, **result[name]})
        result["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report[kind] = result
    destination = Path("evaluation_plots")
    destination.mkdir(exist_ok=True)
    (destination / "optical_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table = pd.DataFrame(comparison)
    table.to_csv(destination / "optical_comparison.csv", index=False)
    pd.DataFrame(events).to_csv(destination / "optical_events.csv", index=False, float_format="%.0f")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
