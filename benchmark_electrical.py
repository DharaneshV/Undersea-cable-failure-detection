"""Train an isolated electrical candidate and compare on separate recordings."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from config import CLASS_NAMES, FAULT_THRESHOLD, SEQ_LEN
from model import CableFaultDetector, build_conv_transformer_autoencoder
from simulator import generate_dataset
from utils import find_optimal_threshold, make_sequences


OUTPUT = Path("evaluation_plots/electrical_candidate")
TRAIN = (11, 12, 13, 14, 15, 16)
VALIDATION = (21, 22)
TEST = (31, 32, 33)


def recordings(seeds):
    return [generate_dataset(n_seconds=420, fault_count=5, seed=seed)[0] for seed in seeds]


def train_candidate():
    tf.keras.utils.set_random_seed(42)
    detector = CableFaultDetector()
    training = recordings(TRAIN)
    # Fit only on training recordings, including the full range of electrical faults.
    detector.electrical_only = True
    detector._scale(pd.concat(training, ignore_index=True), fit=True)
    windows, labels = [], []
    for frame in training:
        windows.append(make_sequences(detector._scale(frame), SEQ_LEN)[::10])
        labels.append(detector._targets(frame)[::10])
    x, y = np.concatenate(windows), np.concatenate(labels)
    if len(np.unique(y)) != len(CLASS_NAMES):
        raise ValueError("Training recordings must cover all four classes")
    detector.model = build_conv_transformer_autoencoder(SEQ_LEN, detector.n_input_features)
    detector.model.fit(x, [x, y], epochs=6, batch_size=64, verbose=2)
    detector.threshold = FAULT_THRESHOLD
    validation = pd.concat([detector.predict(frame).iloc[SEQ_LEN:]
                            for frame in recordings(VALIDATION)])
    detector.threshold = find_optimal_threshold(
        validation.anomaly_score.to_numpy(), validation.label.to_numpy()
    )
    detector.save(str(OUTPUT))
    restored = CableFaultDetector()
    restored.load(str(OUTPUT))
    return restored


def evaluate(detector, frames):
    actual, predicted = [], []
    events = detected = diagnosed = 0
    for frame in frames:
        result = detector.predict(frame).iloc[SEQ_LEN:]
        truth = detector._targets(frame)
        guess = result.fault_diagnosis.map(CLASS_NAMES.index).to_numpy()
        actual.extend(truth)
        predicted.extend(guess)
        # Count each contiguous labeled fault once, including adjacent type changes.
        edges = np.flatnonzero(np.diff(truth)) + 1
        for segment in np.split(np.arange(len(truth)), edges):
            fault = truth[segment[0]]
            if fault == 0:
                continue
            events += 1
            alarms = guess[segment]
            alarms = alarms[alarms != 0]
            if len(alarms):
                detected += 1
                diagnosed += int(np.bincount(alarms).argmax() == fault)
    positive = np.array(actual) != 0
    alarms = np.array(predicted) != 0
    return {
        "events": events, "detected": detected, "correct_majority_diagnosis": diagnosed,
        "precision": precision_score(positive, alarms, zero_division=0),
        "recall": recall_score(positive, alarms, zero_division=0),
        "f1": f1_score(positive, alarms, zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=range(4)).tolist(),
    }


def main():
    candidate = train_candidate()
    baseline = CableFaultDetector()
    baseline.load("checkpoints")
    datasets = {
        "simulation": recordings(TEST),
        "electrical_demo": [pd.read_csv("datasets/showcase_electrical_3min.csv")],
    }
    report = {
        "class_order": CLASS_NAMES,
        "train_seeds": TRAIN,
        "validation_seeds": VALIDATION,
        "test_seeds": TEST,
        "checkpoint_sha256": hashlib.sha256(Path("checkpoints/best_model.keras").read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256((OUTPUT / "conv_transformer_multitask.keras").read_bytes()).hexdigest(),
    }
    for name, detector in [("checkpoint", baseline), ("candidate", candidate)]:
        report[name] = {"threshold": detector.threshold}
        for dataset, frames in datasets.items():
            metrics = evaluate(detector, frames)
            report[name][dataset] = metrics
            print(name, dataset, metrics, flush=True)
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
