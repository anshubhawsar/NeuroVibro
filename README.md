# NeuroVibro: Vibration-Based Machine Health Screening

**Academic vibration analysis project**

- **Developed by:** Vivek Bhawsar (24BSM064) and Suyog (24BSM062)
- **Under the guidance of:** Prof. Vijay Kumar Gupta

**Live demo:** [neurovibro.vercel.app](https://neurovibro.vercel.app/)

**Project report:** [Download the NeuroVibro visual report (PDF)](NeuroVibro_Report_Visual.pdf)

## Project overview

NeuroVibro is a browser-based workbench for vibration-based machine-health screening. It combines three-axis sensor ingestion, CSV replay, digital signal processing, optional ONNX inference, and a Puter.js diagnostic co-pilot. The co-pilot remains available with a deterministic local response when Puter is unavailable.

The project demonstrates the workflow from vibration acquisition to feature extraction and fault screening. It is intended for academic demonstration and further validation, not as certified industrial monitoring equipment.

For step-by-step setup, Puter AI sign-in, data input, troubleshooting, and limitations, see the [NeuroVibro User Manual](USER_MANUAL.md).

### Objectives

- Capture or replay tri-axial acceleration samples from mobile sensors or CSV files.
- Compute an 18-feature vibration and operating-condition vector in a Web Worker.
- Display the frequency spectrum, ISO-style severity screening zone, model probabilities, and sensitivity drivers.
- Explore optional anomaly detection and multi-class classification using synthetic training data exported to ONNX.
- Provide structured, context-aware maintenance explanations through Puter.js without requiring a developer-managed model API key.

### Methodology

Samples are resampled and conditioned in a dedicated worker, windowed, and transformed with a radix-2 FFT. The resulting features combine integrated velocity, time-domain statistics, running-speed harmonics, spectral energy, and machine operating context. A local heuristic model always provides a screening result; the optional training pipeline exports a scaler configuration, Isolation Forest, and XGBoost classifier for browser and API inference. Puter AI is only called when the user submits a chat message.

> **Use limitation:** This application is an engineering screening aid. Phone sensors, synthetic training data, heuristic fallback predictions, and ISO-zone approximations are not certified acceptance measurements or a substitute for site procedures, calibrated instruments, or qualified vibration analysis. Do not make shutdown or operating decisions from this app alone.

## Run the browser app

Serve this directory over localhost so browser workers and available sensor APIs can run:

```powershell
py -m http.server 8765
```

Open <http://127.0.0.1:8765/> and enter the machine operating profile. Then choose **Connect sensor**, **Replay CSV**, or **Run demo CSV**. The demo loads the bundled [demo-vibration.csv](demo-vibration.csv) and automatically calculates illustrative screening results; it is not live machine data or a fault simulation. Use **Download demo CSV** to save an example file.

CSV input requires `ax,ay,az` columns (or three numeric columns without a header), at least 256 valid samples, and acceleration values in m/s². Set **CSV sample rate (Hz)** to match the recording; the demo defaults to 120 Hz. A compatible mobile browser may ask for motion-sensor permission; if no sensor samples arrive, use the demo or a local CSV. Never hold or loosely place a phone on running machinery. Use only a properly secured sensor in an approved setup. ONNX Runtime Web is loaded from jsDelivr; if the library or exported models are unavailable, the app clearly uses its deterministic local heuristic model.

## Puter AI (optional)

The browser app loads [Puter.js](https://docs.puter.com/) and calls `puter.ai.chat()` directly from the browser. No OpenAI/Google developer API key is required or stored by the project. Select **Connect Puter AI** to sign in, then send a message in the co-pilot panel to ask about the current measurement.

Puter usage is associated with the signed-in user's Puter account and may be subject to account limits or charges under Puter's current terms. When a chat message is sent, the current machine profile and measurement context are sent to Puter. Do not send sensitive or restricted machine data unless permitted by your institution or organization. If Puter is unavailable, the co-pilot responds with a local deterministic explanation.

To select a model supported by your Puter account, set an optional browser global before `app.js` loads:

```html
<script>window.VIBRO_PUTER_MODEL = "model-id-from-puter";</script>
```

## Train and export ONNX models

Python 3.10+ is recommended. Create an environment, install dependencies, and run the self-contained synthetic-data training script:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\ml_pipeline\train_and_export.py
```

The script generates 12,000 synthetic feature rows across six classes, fits a `StandardScaler`, a healthy-only `IsolationForest`, and an XGBoost multi-class classifier, calibrates the classifier probabilities on held-out data, and writes these artifacts:

- `ml_pipeline\artifacts\fault_classifier.onnx`
- `ml_pipeline\artifacts\anomaly_detector.onnx`
- `ml_pipeline\artifacts\feature_config.json`

The generated artifacts are intentionally not checked in. Re-train them from this script for the current environment. Training data is synthetic and is not a substitute for a validated machine-specific dataset.

Run the focused DSP and synthetic bearing acceptance tests with Node.js 18+:

```powershell
node --test .\tests\dsp-model.test.js
```

## Run the optional API

In another terminal, with the same Python environment activated:

```powershell
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

The browser app automatically targets `http://127.0.0.1:8000` / `http://localhost:8000` when served from localhost on another port. API routes:

- `GET /api/health` — reports whether exported ONNX inference is available. Puter AI runs in the browser.
- `POST /api/predict` — runs classifier inference if model artifacts are installed; otherwise returns the deterministic local rules result.
- `POST /api/chat` — returns a local fallback answer; interactive AI chat runs through Puter.js in the browser.

The API only allows localhost development origins by default. Configure a reviewed origin allowlist before deployment.
