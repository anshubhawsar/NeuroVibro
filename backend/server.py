"""Optional FastAPI inference and diagnostic co-pilot for NeuroVibro."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "ml_pipeline" / "artifacts"
CLASS_LABELS = [
    "Healthy",
    "Rotor Unbalance",
    "Shaft Misalignment",
    "Bearing Wear / Spalling",
    "Mechanical Looseness",
    "Cavitation / Belt Instability",
]

app = FastAPI(title="NeuroVibro API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8765",
        "http://127.0.0.1:8765",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

feature_config: dict[str, Any] | None = None
onnx_session: Any = None


class PredictRequest(BaseModel):
    features: dict[str, float]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=600)
    context: dict[str, Any] | None = None


@app.on_event("startup")
def load_optional_model() -> None:
    global feature_config, onnx_session
    config_path = ARTIFACTS / "feature_config.json"
    model_path = ARTIFACTS / "fault_classifier.onnx"
    if not config_path.exists() or not model_path.exists():
        return
    try:
        import onnxruntime as ort

        feature_config = json.loads(config_path.read_text(encoding="utf-8"))
        onnx_session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    except Exception as error:
        raise RuntimeError(f"Could not load exported NeuroVibro model: {error}") from error


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "classifier": "onnx" if onnx_session is not None else "local-rules",
        "diagnostics": "local-rules",
    }


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    features = request.features
    if onnx_session is None or feature_config is None:
        return heuristic_prediction(features)
    names = feature_config["feature_names"]
    vector = np.asarray(
        [[
            (float(features.get(name, 0.0)) - mean) / (scale or 1.0)
            for name, mean, scale in zip(
                names, feature_config["scaler_mean"], feature_config["scaler_scale"]
            )
        ]],
        dtype=np.float32,
    )
    outputs = onnx_session.run(None, {onnx_session.get_inputs()[0].name: vector})
    probability_array = next(
        (output for output in outputs if getattr(output, "ndim", 0) == 2 and output.shape[-1] == len(CLASS_LABELS)),
        None,
    )
    if probability_array is None:
        raise HTTPException(status_code=500, detail="Classifier output did not contain six probabilities.")
    temperature = float(feature_config.get("calibration_temperature", 1.0))
    logits = np.log(np.clip(probability_array[0], 1e-8, 1.0)) / temperature
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    ordered = sorted(
        [
            {"class": name, "probability": float(probability)}
            for name, probability in zip(feature_config["class_labels"], probabilities)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )
    return {"predictions": ordered, "source": "onnx"}


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, str]:
    return {"answer": local_chat_answer(request.message, request.context)}


def heuristic_prediction(features: dict[str, float]) -> dict[str, Any]:
    kurtosis = float(features.get("kurtosis", 0))
    crest = float(features.get("crest_factor", 0))
    high = float(features.get("high_freq_band_energy", 0))
    thermal = float(features.get("thermal_rise", 0))
    harmonic = float(features.get("harmonic_ratio_2x_1x", 0))
    axial = float(features.get("axial_to_radial_ratio", 0))
    third = float(features.get("amp_3x", 0))
    first = float(features.get("amp_1x", 0))
    sub_sync = float(features.get("sub_sync_energy", 0))
    entropy = float(features.get("spectral_entropy", 0))
    total = float(features.get("vel_rms_total", 0))
    normalized = float(features.get("load_normalized_vel", 0))
    scores = [
        2.2 - max(0, total - 1) * 0.35 - max(0, kurtosis - 3.2) * 0.9
        - max(0, harmonic - 0.55) * 1.2 - max(0, axial - 0.7) * 0.7,
        -0.5 + min(first, 8) * 0.43 - max(0, harmonic - 0.8) * 0.4,
        -0.6 + max(0, harmonic - 0.55) * 1.8 + max(0, axial - 0.55) * 1.35,
        -1.4 + max(0, kurtosis - 3.5) * 2.4 + max(0, crest - 3) * 0.9
        + max(0, high) * 0.25 + max(0, thermal - 18) * 0.06,
        -0.9 + max(0, harmonic - 0.65) * 0.7 + max(0, third - 0.3) * 0.9
        + max(0, entropy - 0.55) * 2.2,
        -0.9 + max(0, sub_sync) * 1.1 + max(0, entropy - 0.55) * 1.7
        + max(0, normalized - 1.5) * 0.2 - max(0, kurtosis - 4.5) * 3,
    ]
    values = np.asarray(scores)
    probabilities = np.exp(values - values.max())
    probabilities /= probabilities.sum()
    return {
        "predictions": sorted(
            [
                {"class": name, "probability": float(probability)}
                for name, probability in zip(CLASS_LABELS, probabilities)
            ],
            key=lambda item: item["probability"],
            reverse=True,
        ),
        "source": "local-rules",
    }


def local_chat_answer(message: str, context: dict[str, Any] | None) -> str:
    if not context:
        return "Collect a measurement or replay a CSV first. This offline co-pilot can only explain the current screening snapshot."
    machine = context.get("machine", {})
    ml = context.get("ml", {})
    predictions = ml.get("predictions", [])
    primary = predictions[0] if predictions else {}
    fault = primary.get("class", "unclassified")
    confidence = round(float(primary.get("probability", 0)) * 100)
    return (
        f"The current screening ranks {fault} highest at {confidence}% model confidence, with "
        f"anomaly index {ml.get('anomaly_score', 'unknown')}%. The machine is reported at "
        f"{machine.get('rpm', 'unknown')} RPM and {machine.get('load_pct', 'unknown')}% load. "
        "This is not a confirmed diagnosis; verify the spectrum with calibrated instrumentation "
        "and follow the site's approved maintenance procedure."
    )
