"""Check the Bristol and Alibaba exports and replay compatible amplifier streams."""
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.optical import track_alerts
from config import SEQ_LEN
from optical import power_replay


ROOT = Path("datasets/external_research")
BRISTOL = {
    "ADVA": ("BER1", "BER ratios and Q factors", "Missing amplifier input power"),
    "Ciena": ("OPR-OCH", "OPR-OCH, PREBER and QAVG", "Channel power has a different measurement point"),
    "Voyager": ("channel1", "Channel BER ratios and Q factors", "Missing amplifier input power"),
}


def profile(source, data, signals, rule):
    # Cadence of the export. Each individual stream may have additional gaps.
    times = data.time.dropna().drop_duplicates().sort_values()
    intervals = times.diff().dt.total_seconds().dropna() / 60
    return {
        "source": source, "rows": len(data), "signals": signals,
        "median_interval_min": intervals.median(), "max_gap_min": intervals.max(),
        "power_rule": rule, "conv_transformer": "Missing measured OSNR and aligned lab inputs",
    }


def replay_stream(stream):
    """Use the first 60 readings as an unlabeled reference for this amplifier only."""
    ordered = stream.sort_values("time").reset_index(drop=True)
    if ordered.time.duplicated().any() or ordered.time.isna().any():
        raise ValueError("Each amplifier needs distinct, valid timestamps")
    if not np.isfinite(ordered.value).all():
        raise ValueError("Expected finite input power in dBm")
    if len(ordered) <= SEQ_LEN:
        return {"scored_samples": 0, "observed_hours": 0, "alerts": None, "alerts_per_day": None}
    trace = ordered.rename(columns={"time": "timestamp", "value": "optical_power"})
    replay, reference, limit = power_replay(trace, trace.timestamp.iloc[SEQ_LEN])
    scored = replay.iloc[SEQ_LEN:]
    elapsed = scored.timestamp.diff().dt.total_seconds()
    # Hourly snapshots. A missing slot interrupts confirmation and contributes no time.
    gaps = elapsed.gt(3600)
    hours = elapsed[~gaps].sum() / 3600
    alerts = 0
    for _, segment in scored.groupby(gaps.cumsum()):
        starts, _ = track_alerts(segment.anomaly_score.to_numpy() > 0.5)
        alerts += int(starts.sum())
    return {
        "reference_dbm": reference, "limit_dbm": limit, "scored_samples": len(scored),
        "observed_hours": hours, "alerts": alerts,
        "alerts_per_day": alerts * 24 / hours if hours else None,
    }


def main():
    if not (ROOT / "alibaba/data/performance_optical.csv").exists():
        raise SystemExit("Download the field inputs first with python tools/fetch_field_data.py")
    profiles = []
    for vendor, (channel, signals, reason) in BRISTOL.items():
        data = pd.read_csv(ROOT / "bristol" / f"{vendor}_onemonth_15minsampling.csv",
                           usecols=["Date", channel])
        data["time"] = pd.to_datetime(data.Date, format="%d/%m/%Y %H:%M")
        profiles.append(profile(f"Bristol {vendor}", data, signals, reason))

    source = ROOT / "alibaba" / "data"
    for filename, channel, signals, reason in [
        ("ocm", "power", "Channel output power (dBm)", "Measured after the amplifier"),
        ("performance_elec", "value", "Pre-FEC BER ratio", "Missing amplifier input power"),
    ]:
        data = pd.read_csv(source / f"{filename}.csv", usecols=["time", channel]).dropna()
        data["time"] = pd.to_datetime(data.time)
        profiles.append(profile(f"Alibaba {filename}", data, signals, reason))

    optical = pd.read_csv(source / "performance_optical.csv", parse_dates=["time"])
    # Use one typical value per timestamp. Minima and maxima summarize the same scans.
    inputs = optical[optical.item.eq("inputTPM") & optical.stats_type.isin(["avg", "instant"])]
    records = []
    for stat, data in inputs.groupby("stats_type"):
        row = profile(f"Alibaba inputTPM {stat}", data, "EDFA input power (dBm)",
                      "Replay per amplifier with hourly confirmation spacing")
        streams = []
        for (device, component), stream in data.groupby(["device_name", "logical_name"]):
            streams.append({"device": device, "component": component, "statistic": stat,
                            **replay_stream(stream[["time", "value"]])})
        records.extend(streams)
        hours = sum(stream["observed_hours"] for stream in streams)
        alerts = sum(stream["alerts"] or 0 for stream in streams)
        profiles.append({**row, "streams": len(streams), "stream_hours": hours,
                         "alerts": alerts, "alerts_per_stream_day": alerts * 24 / hours if hours else None})
    if not records:
        raise ValueError("No eligible amplifier input power streams found")

    destination = Path("evaluation_plots")
    destination.mkdir(exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(destination / "optical_field_streams.csv", index=False)
    pd.DataFrame(profiles).to_csv(destination / "optical_compatibility.csv", index=False)
    print(table.groupby("statistic")[["scored_samples", "observed_hours", "alerts"]].sum())


if __name__ == "__main__":
    main()
