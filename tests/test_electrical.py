import numpy as np
import pytest

from config import FAULT_TYPES, NORMAL_PROFILES
from model import CableFaultDetector
from simulator import _inject_fault, generate_dataset


@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_configured_fault_changes_sensor_data_only_inside_interval(fault):
    frame, _ = generate_dataset(n_seconds=30, fault_count=0)
    sensors = list(NORMAL_PROFILES)
    before = frame[sensors].copy()
    _inject_fault(frame, fault, 50, 120, np.random.RandomState(7))
    changed = frame[sensors].ne(before).any(axis=1)
    assert changed.iloc[50:170].any()
    assert not changed.iloc[:50].any()
    assert not changed.iloc[170:].any()


def test_electrical_inputs_exclude_fault_location_and_optical_placeholders():
    frame, _ = generate_dataset(n_seconds=30, fault_count=0)
    detector = CableFaultDetector()
    detector.electrical_only = True
    expected = detector._scale(frame, fit=True)
    modified = frame.assign(cable_distance_norm=0.45, optical_osnr=25, optical_ber=-12)
    np.testing.assert_allclose(detector._scale(modified), expected)
