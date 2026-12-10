#!/usr/bin/env python
"""Generate synthetic vibration features and export browser-ready ONNX models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from scipy.optimize import minimize_scalar
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from skl2onnx import convert_sklearn
from xgboost import XGBClassifier


OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"
CLASS_LABELS = [
    "Healthy",
    "Rotor Unbalance",
    "Shaft Misalignment",
    "Bearing Wear / Spalling",
    "Mechanical Looseness",
    "Cavitation / Belt Instability",
]
FEATURE_NAMES = [
    "vel_rms_x",
    "vel_rms_y",
    "vel_rms_z",
    "vel_rms_total",
    "accel_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "amp_1x",
    "amp_2x",
    "amp_3x",
    "harmonic_ratio_2x_1x",
    "sub_sync_energy",
    "high_freq_band_energy",
    "spectral_entropy",
    "load_normalized_vel",
    "thermal_rise",
    "axial_to_radial_ratio",
]


def generate_sample(label: int, rng: np.random.Generator) -> list[float]:
    rpm = rng.uniform(300, 3600)
    load = rng.uniform(10, 120)
    load_factor = max(load / 100, 0.1)
    speed_factor = rpm / 1800
    severity = rng.uniform(0.65, 1.45)
    base = rng.uniform(0.12, 0.55) * load_factor
    a1, a2, a3 = base, base * rng.uniform(0.05, 0.3), base * rng.uniform(0.02, 0.16)
    x, y, z = a1, a1 * rng.uniform(0.55, 0.95), a1 * rng.uniform(0.25, 0.65)
    kurtosis = rng.normal(3.0, 0.18)
    crest = rng.normal(2.2, 0.2)
    skewness = rng.normal(0.0, 0.18)
    sub_sync = rng.uniform(0.02, 0.15)
    high_freq = rng.uniform(0.02, 0.2)
    entropy = rng.uniform(0.35, 0.62)
    thermal = rng.normal(14 + load_factor * 8, 3)

    if label == 1:
        a1 = 0.5 + 0.56 * speed_factor**2 * load_factor * severity
        x, y, z = a1, a1 * rng.uniform(0.65, 1.0), a1 * rng.uniform(0.08, 0.28)
        a2, a3 = a1 * rng.uniform(0.04, 0.18), a1 * rng.uniform(0.02, 0.1)
    elif label == 2:
        a1 = 0.42 + rng.uniform(0.15, 0.35) * severity
        a2 = a1 * rng.uniform(0.85, 1.55)
        x, y, z = a1, a1 * rng.uniform(0.4, 0.9), a2 * rng.uniform(0.8, 1.25)
        thermal += rng.uniform(4, 13)
    elif label == 3:
        a1 = base * rng.uniform(0.6, 1.2)
        x, y, z = a1, a1 * rng.uniform(0.7, 1.2), a1 * rng.uniform(0.6, 1.15)
        kurtosis = rng.uniform(4.5, 9.0)
        crest = rng.uniform(4.5, 8.5)
        high_freq = rng.uniform(0.5, 2.4) * severity
        thermal += rng.uniform(12, 35)
        skewness = rng.normal(0.8, 0.65)
    elif label == 4:
        a1 = base * rng.uniform(0.9, 1.7)
        a2, a3 = a1 * rng.uniform(0.6, 1.0), a1 * rng.uniform(0.45, 0.9)
        x, y, z = a1, a1 * rng.uniform(0.25, 0.8), a1 * rng.uniform(0.3, 0.9)
        entropy = rng.uniform(0.68, 0.98)
        crest = rng.uniform(2.8, 4.8)
    elif label == 5:
        a1 = base * rng.uniform(0.4, 1.0)
        a2, a3 = a1 * rng.uniform(0.1, 0.55), a1 * rng.uniform(0.1, 0.5)
        x, y, z = a1, a1 * rng.uniform(0.65, 1.2), a1 * rng.uniform(0.25, 0.75)
        sub_sync = rng.uniform(0.45, 1.8) * (1.3 - min(load / 150, 0.8))
        entropy = rng.uniform(0.7, 0.99)
        high_freq = rng.uniform(0.2, 1.0)

    noise = rng.normal(1.0, 0.08)
    x, y, z = [max(0.005, value * noise) for value in (x, y, z)]
    a1, a2, a3 = [max(0.002, value * noise) for value in (a1, a2, a3)]
    total_velocity = float(np.sqrt(x * x + y * y + z * z))
    running_frequency = rpm / 60
    accel_peak = a1 * 2 * np.pi * running_frequency / 1000 * rng.uniform(1.3, 2.4)
    harmonic_ratio = a2 / (a1 + 1e-6)
    return [
        x,
        y,
        z,
        total_velocity,
        max(0.01, accel_peak),
        max(1.0, crest + rng.normal(0, 0.12)),
        max(1.5, kurtosis + rng.normal(0, 0.12)),
        skewness + rng.normal(0, 0.12),
        a1,
        a2,
        a3,
        harmonic_ratio,
        max(0.001, sub_sync * rng.uniform(0.85, 1.15)),
        max(0.001, high_freq * rng.uniform(0.85, 1.15)),
        float(np.clip(entropy + rng.normal(0, 0.025), 0.01, 1.0)),
        total_velocity / load_factor,
        thermal + rng.normal(0, 2),
        z / (np.hypot(x, y) + 1e-6),
    ]


def generate_dataset(samples_per_class: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    features = []
    labels = []
    for label in range(len(CLASS_LABELS)):
        for _ in range(samples_per_class):
            features.append(generate_sample(label, rng))
            labels.append(label)
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def calibrate_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    logits = np.log(np.clip(probabilities, 1e-8, 1.0))

    def negative_log_likelihood(temperature: float) -> float:
        scaled = logits / temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        normalized = np.exp(scaled)
        normalized /= normalized.sum(axis=1, keepdims=True)
        return float(-np.log(np.clip(normalized[np.arange(len(labels)), labels], 1e-8, 1.0)).mean())

    result = minimize_scalar(negative_log_likelihood, bounds=(0.5, 5.0), method="bounded")
    return float(result.x)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    features, labels = generate_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)

    healthy = x_train_scaled[y_train == 0]
    anomaly_detector = IsolationForest(
        n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1
    ).fit(healthy)
    classifier = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(CLASS_LABELS),
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
    )
    classifier.fit(x_train_scaled, y_train)
    probabilities = classifier.predict_proba(x_test_scaled)
    temperature = calibrate_temperature(probabilities, y_test)
    accuracy = float((classifier.predict(x_test_scaled) == y_test).mean())

    initial_type = [("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))]
    classifier_onnx = convert_xgboost(
        classifier.get_booster(),
        initial_types=initial_type,
        target_opset=15,
        options={"zipmap": False},
    )
    anomaly_onnx = convert_sklearn(
        anomaly_detector,
        initial_types=initial_type,
        target_opset={"": 15, "ai.onnx.ml": 3},
        options={id(anomaly_detector): {"score_samples": True}},
    )
    (OUTPUT_DIR / "fault_classifier.onnx").write_bytes(classifier_onnx.SerializeToString())
    (OUTPUT_DIR / "anomaly_detector.onnx").write_bytes(anomaly_onnx.SerializeToString())

    config = {
        "feature_names": FEATURE_NAMES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "class_labels": CLASS_LABELS,
        "calibration_temperature": temperature,
        "feature_importances": {
            name: float(value)
            for name, value in zip(FEATURE_NAMES, classifier.feature_importances_)
        },
        "validation_accuracy": accuracy,
        "training_samples": int(len(features)),
        "anomaly_score_semantics": "IsolationForest decision_function; lower values are more anomalous.",
    }
    (OUTPUT_DIR / "feature_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"Exported models to {OUTPUT_DIR}")
    print(f"Held-out accuracy: {accuracy:.3f}; calibration temperature: {temperature:.3f}")


if __name__ == "__main__":
    main()
