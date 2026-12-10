# NeuroVibro User Manual

## 1. Start NeuroVibro

1. Open a terminal in the project folder.
2. Start a local web server:

   ```powershell
   python -m http.server 8765
   ```

3. Open <http://127.0.0.1:8765/> in a modern browser.

The optional FastAPI server and exported ONNX models are not required to use the browser app or Puter AI.

## 2. Connect Puter AI

Puter.js is included in the page. NeuroVibro does not need an OpenAI, Google, or Puter developer API key.

1. Ensure the browser is online and the Puter.js script can load from <https://js.puter.com/v2/>.
2. In NeuroVibro, click **Connect Puter AI**.
3. Complete the Puter sign-in or authorization flow in the browser popup. If you already have a Puter session, it may complete without asking you to sign in again.
4. Return to NeuroVibro. The button should read **Puter connected**.
5. Collect a measurement, then type a question in the **Diagnostic Co-Pilot** panel and select **Send**.

The chat call is sent directly from the browser using `puter.ai.chat()`. The current machine profile and measurement snapshot are sent to Puter only when you submit a chat message. The request can include the machine profile, ISO screening zone, vibration features, fault probabilities, peak frequencies, and feature drivers.

Puter usage is associated with the signed-in user's account. Account limits or charges may apply under Puter's current terms. Check your account and institutional or organizational data-sharing rules before sending real machine telemetry.

## 3. Use the local fallback

If Puter.js cannot load, sign-in fails, or an AI request errors, the co-pilot replies with a local deterministic explanation. Sensor capture, CSV replay, charts, model probabilities, and the feature vector remain available. No developer API key is needed for this fallback.

If the Puter connection fails:

- Confirm the app is opened over `http://localhost` / `http://127.0.0.1` or HTTPS, not directly as a `file://` URL.
- Check the internet connection and browser popup permissions.
- Check that the Puter.js script is not blocked by a network filter or browser extension.
- Refresh the page and click **Connect Puter AI** again.
- Continue with the local report if sign-in or service access is unavailable.

## 4. Collect and inspect vibration data

- **Machine profile:** enter machine type, class, speed, load, temperatures, and time since maintenance first. These values contextualize screening results; they do not replace measured sensor data.
- **Live sensor:** choose **Connect sensor** in a compatible mobile browser and grant motion permission if requested. Results appear after a complete sample window. If the page reports no sensor input, check device support and permissions or use CSV instead.
- **Sensor safety:** never hold or loosely place a phone on running machinery. Use an approved, secure sensor mount on a safe guarded housing only with qualified supervision. A phone sensor is not calibrated industrial instrumentation.
- **Demo CSV:** choose **Run demo CSV** to load the bundled `demo-vibration.csv` and calculate example results automatically, or choose **Download demo CSV** beside the upload control to save a copy. This synthetic illustrative sample is not live machine data, a fault simulation, or a confirmed diagnosis.
- **CSV replay:** choose **Replay CSV** to select a local file. Provide `ax,ay,az` columns or three numeric columns without a header, with at least 256 valid rows. Values are interpreted as m/s². Set **CSV sample rate (Hz)** to match the recording; it defaults to 120 Hz.
- **Save baseline / Export CSV:** save a local browser baseline or download the current spectrum for further review.
- **View all 18 extracted features:** expand the feature-vector disclosure below **Feature drivers**.

## 5. Optional Puter model selection

Puter.js chooses its default AI model unless you set a model ID supported by your Puter account. To set one, add this before the deferred Puter, `ml-engine.js`, and `app.js` scripts in `index.html`:

```html
<script>window.VIBRO_PUTER_MODEL = "your-supported-model-id";</script>
```

Check Puter's current model catalog and options in the [Puter.js AI chat documentation](https://docs.puter.com/AI/chat/). Do not put an API key in this setting.

## 6. Engineering limitations

NeuroVibro is an academic screening demonstration. Synthetic samples and local model outputs are not validated against a machine-specific field dataset. Phone accelerometers may be uncalibrated or low-rate, ISO-style zones are indicative, and an AI explanation is not a confirmed root cause. Verify findings with calibrated instrumentation and qualified personnel, and follow the site's approved maintenance and safety procedures.
