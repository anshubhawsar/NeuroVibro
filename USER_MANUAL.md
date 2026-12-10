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

- **Mobile sensor:** click **Start** on a compatible mobile browser and grant motion-sensor permission if requested. Press the phone firmly against a rigid surface; results depend strongly on mounting and phone sensor quality.
- **CSV replay:** choose a local CSV file using **Replay CSV**. Provide `ax,ay,az` columns or three numeric columns without a header. Values are interpreted as m/s².
- **Machine profile:** enter machine type, class, speed, load, temperatures, and time since maintenance. These values contextualize the screening and do not replace measured sensor data.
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
