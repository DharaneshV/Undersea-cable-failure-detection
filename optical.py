"""Optical testbed replay using measured amplifier power and receiver samples."""
import numpy as np
import pandas as pd

from config import SEQ_LEN

# Phase boundaries published by Network-And-Services/optical-failure-dataset.
PHASE_START = {
    "optical_HardFailure_dataset.csv": 1623423687,
    "optical_SoftFailure_dataset.csv": 1624471536,
}


def optical_trace(raw):
    """Use amplifier timestamps and only receiver readings available by that time."""
    data = raw.sort_values("Timestamp")
    amp = data.loc[data.ID == "Ampli1", ["Timestamp", "InputPower", "Failure"]]
    rx = data.loc[data.ID == "SPO2/18/11", ["Timestamp", "OSNR", "BER"]]
    if amp.empty or rx.empty or not amp.Failure.dropna().isin([0, 1]).all():
        raise ValueError("Expected Ampli1, SPO2/18/11 and binary failure annotations")
    joined = pd.merge_asof(amp, rx, on="Timestamp", direction="backward", tolerance=6)
    joined = joined.dropna(subset=["InputPower", "OSNR", "BER"])
    return pd.DataFrame({
        "timestamp": joined.Timestamp,
        "optical_power": joined.InputPower,
        "optical_osnr": joined.OSNR,
        "optical_ber": np.log10(joined.BER.clip(lower=1e-20)),
        "cable_domain_id": 1,
        "label": joined.Failure.fillna(0).astype(int),
    }).reset_index(drop=True)


def power_replay(trace, boundary):
    normal = trace.loc[trace.timestamp < boundary, "optical_power"]
    if len(normal) < SEQ_LEN or trace.timestamp.max() <= boundary:
        raise ValueError("Recording must span both reference and evaluation periods")
    reference = normal.median()
    limit = min(reference - 6.0, normal.min() - 1.0)
    frame = trace.iloc[len(normal) - SEQ_LEN:].copy().reset_index(drop=True)
    # A score of 0.5 represents the calibrated power limit, not a probability.
    drop = reference - frame.optical_power
    frame["anomaly_score"] = (drop / (2 * (reference - limit))).clip(0, 1)
    frame["fault_diagnosis"] = "Optical power drop"
    frame["cable_domain_id"] = 1
    return frame, reference, limit
