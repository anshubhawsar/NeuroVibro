"use strict";

(() => {
  const BUFFER_SIZE = 256;
  const HOP_SIZE = 24;
  const SENSOR_SAMPLE_TIMEOUT_MS = 5000;
  const BASELINE_KEY = "webvibro.baseline.v1";
  const VIRIDIS = [
    [68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142],
    [33, 144, 141], [39, 173, 129], [92, 200, 99], [170, 220, 50],
    [253, 231, 37]
  ];

  const el = {
    statusDot: document.getElementById("status-dot"),
    statusText: document.getElementById("status-text"),
    machineClass: document.getElementById("machine-class"),
    machineType: document.getElementById("machine-type"),
    axis: document.getElementById("axis-select"),
    csvSampleRate: document.getElementById("csv-sample-rate"),
    rpm: document.getElementById("rpm-input"),
    load: document.getElementById("load-input"),
    housingTemp: document.getElementById("housing-temp"),
    ambientTemp: document.getElementById("ambient-temp"),
    runtimeHours: document.getElementById("runtime-hours"),
    start: document.getElementById("start-button"),
    csv: document.getElementById("csv-input"),
    demoCsv: document.getElementById("demo-csv-button"),
    baseline: document.getElementById("baseline-button"),
    export: document.getElementById("export-button"),
    puterConnect: document.getElementById("puter-connect"),
    banner: document.getElementById("message-banner"),
    rms: document.getElementById("rms-value"),
    zone: document.getElementById("zone-badge"),
    delta: document.getElementById("baseline-delta"),
    warning: document.getElementById("step-warning"),
    sampleRate: document.getElementById("sample-rate"),
    nyquist: document.getElementById("nyquist-rate"),
    dominantFrequency: document.getElementById("dominant-frequency"),
    dominantRpm: document.getElementById("dominant-rpm"),
    primaryFault: document.getElementById("primary-fault"),
    faultConfidence: document.getElementById("fault-confidence"),
    anomalyScore: document.getElementById("anomaly-score"),
    modelStatus: document.getElementById("model-status"),
    thermalRise: document.getElementById("thermal-rise"),
    kurtosis: document.getElementById("kurtosis-value"),
    probabilities: document.getElementById("probability-list"),
    features: document.getElementById("feature-list"),
    allFeatures: document.getElementById("all-features"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    chatMessages: document.getElementById("chat-messages"),
    peaksBody: document.getElementById("peaks-body"),
    peakCount: document.getElementById("peak-count"),
    spectrum: document.getElementById("spectrum-canvas"),
    waterfall: document.getElementById("waterfall-canvas")
  };

  let worker = null;
  let running = false;
  let highPass = false;
  let wakeLock = null;
  let sensorTimeout = null;
  let csvTimer = null;
  let latestMlResult = null;
  let sequence = 0;
  let lastResult = null;
  let baselineValue = loadBaseline();
  let timestamps = new Float64Array(BUFFER_SIZE);
  let samples = [new Float64Array(BUFFER_SIZE), new Float64Array(BUFFER_SIZE), new Float64Array(BUFFER_SIZE)];
  let writeIndex = 0;
  let samplesSeen = 0;
  let samplesSinceFrame = 0;

  try {
    worker = new Worker(new URL("./dsp-worker.js", window.location.href));
    worker.onmessage = handleWorkerMessage;
    worker.onerror = (event) => {
      showError("The DSP worker failed. Reload the page before starting another measurement.");
      setStatus("Analysis error", "error");
      event.preventDefault();
    };
  } catch (error) {
    showError("This browser could not start the DSP worker. Use a modern browser with Web Worker support.");
    setStatus("Unavailable", "error");
  }

  el.start.addEventListener("click", async () => {
    if (running) {
      stopMeasurement();
      return;
    }
    if (!worker) {
      showError("DSP worker is unavailable. Reload the page or use a modern browser.");
      return;
    }
    await startSensors();
  });

  el.axis.addEventListener("change", resetBuffer);
  el.machineClass.addEventListener("change", () => {
    if (lastResult) renderResult(lastResult);
  });
  el.baseline.addEventListener("click", toggleBaseline);
  el.export.addEventListener("click", exportCsv);
  el.csv.addEventListener("change", replayCsv);
  el.demoCsv.addEventListener("click", loadDemoCsv);
  el.puterConnect.addEventListener("click", connectPuter);
  el.chatForm.addEventListener("submit", sendChatMessage);
  window.addEventListener("resize", () => {
    if (lastResult) drawSpectrum(lastResult);
    resizeWaterfall();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && running && !wakeLock) acquireWakeLock();
  });

  updateBaselineButton();
  resizeWaterfall();
  drawSpectrum(null);
  if (window.VibroML) {
    window.VibroML.loadModels().then((status) => {
      el.modelStatus.textContent = status;
    });
  }

  async function startSensors() {
    if (!window.isSecureContext) {
      showError("Motion sensors require a secure context. Open this site over HTTPS (or localhost).");
      setStatus("Secure connection required", "error");
      return;
    }
    if (!("DeviceMotionEvent" in window)) {
      showError("Device motion is unavailable in this browser. Use Replay CSV or run the demo CSV.");
      setStatus("Sensor unavailable", "error");
      return;
    }

    try {
      if (typeof DeviceMotionEvent.requestPermission === "function") {
        const permission = await DeviceMotionEvent.requestPermission();
        if (permission !== "granted") {
          showError("Motion access was denied. Allow Motion & Orientation Access in device settings, then try again.");
          setStatus("Permission denied", "error");
          return;
        }
      }
      stopSensorListener();
      resetBuffer();
      highPass = false;
      running = true;
      hideError();
      window.addEventListener("devicemotion", onDeviceMotion);
      el.start.textContent = "Stop measurement";
      setStatus("Waiting for sensor samples", "active");
      sensorTimeout = window.setTimeout(() => {
        sensorTimeout = null;
        if (running && samplesSeen === 0) {
          showError("No sensor samples received. Check device support and motion permission, or run the demo CSV.");
          setStatus("No sensor input", "error");
        }
      }, SENSOR_SAMPLE_TIMEOUT_MS);
      acquireWakeLock();
    } catch (error) {
      showError("Motion permission could not be requested. Check browser permissions and try again.");
      setStatus("Permission error", "error");
    }
  }

  function onDeviceMotion(event) {
    if (!running) return;
    const acceleration = event.acceleration;
    const fallback = !acceleration || acceleration.x == null ||
      !Number.isFinite(acceleration.x);
    const source = fallback ? event.accelerationIncludingGravity : acceleration;
    if (!source || !Number.isFinite(source.x) || !Number.isFinite(source.y) || !Number.isFinite(source.z)) {
      return;
    }
    if (samplesSeen === 0) {
      if (sensorTimeout !== null) window.clearTimeout(sensorTimeout);
      sensorTimeout = null;
      hideError();
      setStatus("Collecting sensor samples", "active");
    }
    highPass = fallback;
    appendSample(performance.now(), [source.x, source.y, source.z]);
    if (samplesSeen >= BUFFER_SIZE) setStatus(fallback ? "Measuring · gravity filtered" : "Measuring", "active");
  }

  function appendSample(time, axisValues) {
    timestamps[writeIndex] = time;
    for (let axis = 0; axis < 3; axis++) {
      samples[axis][writeIndex] = Number.isFinite(axisValues[axis]) ? axisValues[axis] : 0;
    }
    writeIndex = (writeIndex + 1) % BUFFER_SIZE;
    samplesSeen = Math.min(BUFFER_SIZE, samplesSeen + 1);
    samplesSinceFrame++;
    if (samplesSeen < BUFFER_SIZE || samplesSinceFrame < HOP_SIZE) return;
    samplesSinceFrame = 0;
    const orderedTimes = new Float64Array(BUFFER_SIZE);
    const orderedAxes = [new Float64Array(BUFFER_SIZE), new Float64Array(BUFFER_SIZE), new Float64Array(BUFFER_SIZE)];
    for (let i = 0; i < BUFFER_SIZE; i++) {
      const sourceIndex = (writeIndex + i) % BUFFER_SIZE;
      orderedTimes[i] = timestamps[sourceIndex];
      for (let axis = 0; axis < 3; axis++) orderedAxes[axis][i] = samples[axis][sourceIndex];
    }
    worker.postMessage({
      timestamps: orderedTimes,
      axes: orderedAxes,
      needsHighPass: highPass,
      axis: el.axis.value,
      machineClass: el.machineClass.value,
      rpm: Number(el.rpm.value),
      loadPct: Number(el.load.value),
      housingTemp: Number(el.housingTemp.value),
      ambientTemp: Number(el.ambientTemp.value),
      sequence: ++sequence
    }, [orderedTimes.buffer, ...orderedAxes.map((axis) => axis.buffer)]);
  }

  function handleWorkerMessage(event) {
    const result = event.data;
    if (result.type === "error") {
      showError(result.message || "The DSP worker could not analyze this sample window.");
      return;
    }
    if (!running || result.sequence < sequence) return;
    lastResult = result;
    renderResult(result);
    el.export.disabled = false;
    setStatus(highPass ? "Measuring · gravity filtered" : "Measuring", "active");
  }

  function renderResult(result) {
    el.rms.textContent = formatNumber(result.rmsVelocity, 2);
    const zoneNames = { A: "Good", B: "Satisfactory", C: "Unsatisfactory", D: "Unacceptable" };
    el.zone.className = `zone-badge zone-${result.zone.toLowerCase()}`;
    el.zone.textContent = `Zone ${result.zone} · ${zoneNames[result.zone]}`;
    el.sampleRate.textContent = formatNumber(result.sampleRate, 1);
    el.nyquist.textContent = `${formatNumber(result.nyquist, 1)} Hz`;
    const primary = result.peaks[0];
    el.dominantFrequency.textContent = primary ? formatNumber(primary.frequency, 2) : "—";
    el.dominantRpm.textContent = primary ? `${primary.rpm} RPM` : "—";
    const features = result.features || {};
    el.thermalRise.textContent = formatNumber(features.thermal_rise, 1);
    el.kurtosis.textContent = formatNumber(features.kurtosis, 2);
    renderBaselineDelta(result.rmsVelocity);
    renderPeaks(result.peaks);
    drawSpectrum(result);
    drawWaterfall(result);
    renderFeatureVector(features);
    if (window.VibroML) {
      window.VibroML.predict(features).then((prediction) => {
        if (lastResult !== result) return;
        latestMlResult = prediction;
        renderPrediction(prediction);
      }).catch((error) => {
        showError(`Model inference failed: ${error.message}`);
      });
    }
  }

  function renderPrediction(prediction) {
    const primary = prediction.predictions[0];
    if (!primary) return;
    el.primaryFault.textContent = primary.class;
    el.faultConfidence.textContent = `${Math.round(primary.probability * 100)}% confidence`;
    el.anomalyScore.textContent = String(prediction.anomaly_score);
    el.modelStatus.textContent = window.VibroML.modelState;
    el.probabilities.replaceChildren(...prediction.predictions.map((item) => {
      const row = document.createElement("div");
      row.className = "probability-row";
      const label = document.createElement("span");
      label.className = "probability-label";
      label.textContent = item.class;
      const track = document.createElement("span");
      track.className = "probability-track";
      const fill = document.createElement("span");
      fill.className = "probability-fill";
      fill.style.width = `${Math.max(0, Math.min(100, item.probability * 100))}%`;
      track.appendChild(fill);
      const value = document.createElement("strong");
      value.textContent = `${Math.round(item.probability * 100)}%`;
      row.append(label, track, value);
      return row;
    }));
    const drivers = prediction.top_drivers || [];
    if (!drivers.length) {
      el.features.innerHTML = '<p class="empty-analysis">No features currently increase the predicted class score.</p>';
      return;
    }
    el.features.replaceChildren(...drivers.map((driver) => {
      const row = document.createElement("div");
      row.className = "feature-driver";
      const text = document.createElement("span");
      text.textContent = driver.description;
      const bar = document.createElement("span");
      bar.className = "driver-bar";
      bar.style.width = `${Math.min(100, Math.max(8, driver.contribution))}%`;
      row.append(text, bar);
      return row;
    }));
  }

  function renderFeatureVector(features) {
    const entries = Object.entries(features);
    el.allFeatures.replaceChildren(...entries.map(([name, value]) => {
      const row = document.createElement("div");
      row.className = "all-feature-row";
      const label = document.createElement("span");
      label.textContent = name;
      const reading = document.createElement("strong");
      reading.textContent = formatNumber(value, 3);
      row.append(label, reading);
      return row;
    }));
    document.getElementById("feature-count").textContent = `${entries.length} features · live`;
  }

  async function connectPuter() {
    if (!window.puter || !window.puter.auth || typeof window.puter.auth.signIn !== "function") {
      showError("Puter.js could not load. Check the network connection; the local screening charts will remain available.");
      return;
    }
    try {
      await window.puter.auth.signIn();
      el.puterConnect.textContent = "Puter connected";
      el.modelStatus.textContent = "Puter AI ready · usage is associated with your Puter account";
      hideError();
    } catch (error) {
      showError(`Puter sign-in failed: ${error.message}`);
    }
  }

  async function callPuterAI(messages) {
    if (!window.puter || !window.puter.ai || typeof window.puter.ai.chat !== "function") {
      throw new Error("Puter.js is unavailable.");
    }
    const options = {
      temperature: 0.2,
      max_tokens: 1200,
      normalize: true
    };
    if (window.VIBRO_PUTER_MODEL) options.model = window.VIBRO_PUTER_MODEL;
    const response = await window.puter.ai.chat(messages, options);
    const content = response && response.message ? response.message.content : null;
    if (typeof content === "string" && content.trim()) return content;
    if (Array.isArray(content)) {
      const text = content.filter((part) => part && typeof part.text === "string")
        .map((part) => part.text).join("");
      if (text) return text;
    }
    throw new Error("Puter AI returned no text.");
  }

  function buildTelemetryContext() {
    return {
      machine: {
        type: el.machineType.value,
        iso_class: el.machineClass.value,
        rpm: Number(el.rpm.value),
        load_pct: Number(el.load.value),
        runtime_hours: Number(el.runtimeHours.value),
        thermal_rise: lastResult.features.thermal_rise
      },
      iso_zone: lastResult.zone,
      vel_rms_total: lastResult.totalVelocityRms,
      ml: {
        anomaly_score: latestMlResult.anomaly_score,
        predictions: latestMlResult.predictions.slice(0, 3),
        top_drivers: latestMlResult.top_drivers
      },
      features: lastResult.features,
      peaks: lastResult.peaks
    };
  }

  async function sendChatMessage(event) {
    event.preventDefault();
    const question = el.chatInput.value.trim();
    if (!question) return;
    appendChatMessage("You", question);
    el.chatInput.value = "";
    try {
      const answer = await callPuterAI([
        {
          role: "system",
          content: "You are a cautious vibration-maintenance co-pilot. Use the supplied current telemetry snapshot only; state uncertainty, do not claim a confirmed diagnosis or recommend unsafe operating changes, and defer to site safety procedures."
        },
        {
          role: "user",
          content: JSON.stringify({
            question,
            current_snapshot: lastResult && latestMlResult ? buildTelemetryContext() : null
          })
        }
      ]);
      appendChatMessage("Puter AI", answer);
    } catch (error) {
      appendChatMessage("Local co-pilot", `${localChatReply()} (Puter AI unavailable: ${error.message})`);
    }
  }

  function localChatReply() {
    if (!lastResult || !latestMlResult) {
      return "Collect a measurement or replay a CSV first. This offline co-pilot can only explain the current screening snapshot.";
    }
    const fault = latestMlResult.predictions[0].class;
    return `The current local screening ranks ${fault} highest at ${Math.round(latestMlResult.predictions[0].probability * 100)}% with an anomaly index of ${latestMlResult.anomaly_score}%. ` +
      `The operating point is ${el.rpm.value} RPM at ${el.load.value}% load; measured Zone ${lastResult.zone} and kurtosis ${formatNumber(lastResult.features.kurtosis, 2)} are context, not a confirmed diagnosis. ` +
      `Confirm with calibrated instrumentation and your site's maintenance procedure.`;
  }

  function appendChatMessage(sender, text) {
    const message = document.createElement("p");
    message.className = "chat-message";
    const label = document.createElement("strong");
    label.textContent = `${sender}: `;
    message.append(label, document.createTextNode(text));
    el.chatMessages.appendChild(message);
    el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  }

  async function loadDemoCsv() {
    try {
      const response = await fetch("./demo-vibration.csv");
      if (!response.ok) throw new Error(`Request failed with status ${response.status}.`);
      const file = new File([await response.text()], "demo-vibration.csv", { type: "text/csv" });
      await replayCsvFile(file, true);
    } catch (error) {
      showError(`Demo CSV could not be loaded: ${error.message}`);
      setStatus("Demo CSV unavailable", "error");
    }
  }

  async function replayCsv(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    await replayCsvFile(file, false);
  }

  async function replayCsvFile(file, isDemo) {
    try {
      const text = await file.text();
      const records = parseTelemetryCsv(text);
      if (!records.length) throw new Error("No numeric ax, ay, and az rows were found.");
      if (records.length < BUFFER_SIZE) {
        throw new Error(`At least ${BUFFER_SIZE} valid samples are required to calculate results.`);
      }
      const sampleRate = Number(el.csvSampleRate.value);
      if (!Number.isFinite(sampleRate) || sampleRate < 10 || sampleRate > 5000) {
        throw new Error("CSV sample rate must be between 10 and 5000 Hz.");
      }
      stopMeasurement();
      running = true;
      resetBuffer();
      hideError();
      setStatus(isDemo ? "Replaying demo CSV" : `Replaying ${file.name}`, "active");
      el.start.textContent = "Stop measurement";
      let index = 0;
      const replayStartTime = performance.now();
      const sampleIntervalMs = 1000 / sampleRate;
      csvTimer = window.setInterval(() => {
        if (index >= records.length) {
          window.clearInterval(csvTimer);
          csvTimer = null;
          running = false;
          el.start.textContent = "Connect sensor";
          setStatus(isDemo ? "Demo results · illustrative only" : "CSV replay complete", "");
          releaseWakeLock();
          return;
        }
        const sampleIndex = index++;
        appendSample(replayStartTime + sampleIndex * sampleIntervalMs, records[sampleIndex]);
      }, 1000 / 120);
    } catch (error) {
      showError(`${isDemo ? "Demo CSV" : "CSV replay"} failed: ${error.message}`);
      setStatus(isDemo ? "Demo CSV failed" : "CSV replay failed", "error");
    } finally {
      el.csv.value = "";
    }
  }

  function parseTelemetryCsv(text) {
    const lines = text.split(/\r?\n/).filter((line) => line.trim());
    if (!lines.length) return [];
    const first = parseCsvLine(lines[0]).map((value) => value.trim().toLowerCase());
    const hasHeader = first.some((value) => /[a-z]/i.test(value));
    const headers = hasHeader ? first : null;
    const start = hasHeader ? 1 : 0;
    const indexes = headers
      ? ["ax", "ay", "az"].map((key) => headers.findIndex((header) => [key, `accel_${key[1]}`, key[1]].includes(header)))
      : [0, 1, 2];
    if (indexes.some((index) => index < 0)) throw new Error("CSV header must include ax, ay, and az columns.");
    const records = [];
    for (let i = start; i < lines.length; i++) {
      const columns = parseCsvLine(lines[i]);
      const values = indexes.map((index) => Number(columns[index]));
      if (values.every(Number.isFinite)) records.push(values);
    }
    return records;
  }

  function parseCsvLine(line) {
    const result = [];
    let value = "";
    let quoted = false;
    for (let i = 0; i < line.length; i++) {
      const char = line[i];
      if (char === '"' && line[i + 1] === '"' && quoted) {
        value += '"';
        i++;
      } else if (char === '"') quoted = !quoted;
      else if (char === "," && !quoted) {
        result.push(value);
        value = "";
      } else value += char;
    }
    result.push(value);
    return result;
  }

  function renderPeaks(peaks) {
    el.peakCount.textContent = `${peaks.length} component${peaks.length === 1 ? "" : "s"}`;
    if (!peaks.length) {
      el.peaksBody.innerHTML = '<tr class="empty-row"><td colspan="5">No clear local peaks above 3 Hz yet.</td></tr>';
      return;
    }
    el.peaksBody.replaceChildren(...peaks.map((peak, index) => {
      const row = document.createElement("tr");
      const fields = [
        `#${index + 1}`,
        `${formatNumber(peak.frequency, 2)} Hz`,
        `${peak.rpm} RPM`,
        `${formatNumber(peak.velocity, 2)} mm/s`,
        peak.diagnostic
      ];
      for (const value of fields) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.appendChild(cell);
      }
      return row;
    }));
  }

  function renderBaselineDelta(value) {
    if (baselineValue === null || baselineValue <= 0) {
      el.delta.textContent = "Baseline not set";
      el.delta.className = "delta-reading";
      el.warning.hidden = true;
      return;
    }
    const change = ((value - baselineValue) / baselineValue) * 100;
    el.delta.textContent = `${change >= 0 ? "+" : ""}${formatNumber(change, 1)}% vs baseline`;
    el.delta.className = `delta-reading ${change > 0 ? "positive" : "negative"}`;
    el.warning.hidden = !(change > 25);
  }

  function toggleBaseline() {
    if (baselineValue !== null) {
      try {
        localStorage.removeItem(BASELINE_KEY);
        baselineValue = null;
        updateBaselineButton();
        if (lastResult) renderBaselineDelta(lastResult.rmsVelocity);
        hideError();
      } catch (error) {
        showError("The baseline could not be cleared from this browser's storage.");
      }
      return;
    }
    if (!lastResult || !(lastResult.rmsVelocity > 0)) {
      showError("Wait for a live RMS reading before saving a healthy baseline.");
      return;
    }
    try {
      localStorage.setItem(BASELINE_KEY, JSON.stringify({
        value: lastResult.rmsVelocity,
        savedAt: new Date().toISOString()
      }));
      baselineValue = lastResult.rmsVelocity;
      updateBaselineButton();
      renderBaselineDelta(lastResult.rmsVelocity);
      hideError();
    } catch (error) {
      showError("The baseline could not be saved. Check browser storage settings.");
    }
  }

  function loadBaseline() {
    try {
      const stored = localStorage.getItem(BASELINE_KEY);
      if (!stored) return null;
      const value = JSON.parse(stored).value;
      return Number.isFinite(value) && value > 0 ? value : null;
    } catch (error) {
      showError("A saved baseline could not be read from this browser's storage.");
      return null;
    }
  }

  function updateBaselineButton() {
    el.baseline.textContent = baselineValue === null ? "Save baseline" : "Clear baseline";
  }

  function exportCsv() {
    if (!lastResult) {
      showError("Collect a spectrum before exporting.");
      return;
    }
    const rows = [
      ["NeuroVibro spectrum export"],
      ["Snapshot time", new Date().toISOString()],
      ["Machine class", el.machineClass.value],
      ["Axis", el.axis.value],
      ["Sample rate (Hz)", lastResult.sampleRate],
      ["Nyquist (Hz)", lastResult.nyquist],
      ["Velocity RMS (mm/s)", lastResult.rmsVelocity],
      ["ISO zone", lastResult.zone],
      [],
      ["Frequency (Hz)", "Velocity peak (mm/s)"]
    ];
    for (let i = 1; i < lastResult.freqs.length; i++) {
      rows.push([lastResult.freqs[i], lastResult.velSpectrum[i]]);
    }
    const csv = rows.map((row) => row.map(csvCell).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `webvibro-spectrum-${new Date().toISOString().replace(/[:.]/g, "-")}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function csvCell(value) {
    const text = value == null ? "" : String(value);
    return `"${text.replace(/"/g, '""')}"`;
  }

  function stopMeasurement() {
    running = false;
    stopSensorListener();
    if (csvTimer !== null) {
      window.clearInterval(csvTimer);
      csvTimer = null;
    }
    if (sensorTimeout !== null) {
      window.clearTimeout(sensorTimeout);
      sensorTimeout = null;
    }
    el.start.textContent = "Connect sensor";
    setStatus("Measurement stopped", "");
    releaseWakeLock();
  }

  function stopSensorListener() {
    window.removeEventListener("devicemotion", onDeviceMotion);
  }

  function resetBuffer() {
    timestamps = new Float64Array(BUFFER_SIZE);
    samples = [new Float64Array(BUFFER_SIZE), new Float64Array(BUFFER_SIZE), new Float64Array(BUFFER_SIZE)];
    writeIndex = 0;
    samplesSeen = 0;
    samplesSinceFrame = 0;
    sequence++;
  }

  async function acquireWakeLock() {
    if (!("wakeLock" in navigator) || wakeLock) return;
    try {
      wakeLock = await navigator.wakeLock.request("screen");
      wakeLock.addEventListener("release", () => { wakeLock = null; });
    } catch (error) {
      showError("Screen Wake Lock was unavailable; keep the display awake during this measurement.");
    }
  }

  function releaseWakeLock() {
    if (!wakeLock) return;
    const lock = wakeLock;
    wakeLock = null;
    lock.release().catch(() => {
      showError("The screen wake lock could not be released cleanly.");
    });
  }

  function setStatus(message, state) {
    el.statusText.textContent = message;
    el.statusDot.className = `status-dot${state ? ` ${state}` : ""}`;
  }

  function showError(message) {
    el.banner.textContent = message;
    el.banner.hidden = false;
  }

  function hideError() {
    el.banner.hidden = true;
    el.banner.textContent = "";
  }

  function formatNumber(value, digits) {
    return Number.isFinite(value) ? value.toFixed(digits) : "—";
  }

  function drawSpectrum(result) {
    const canvas = el.spectrum;
    const { ctx, width, height } = prepareCanvas(canvas);
    if (!ctx) return;
    const left = 43;
    const right = 12;
    const top = 10;
    const bottom = 28;
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#141b22";
    ctx.fillRect(left, top, plotWidth, plotHeight);

    const nyquist = result ? result.nyquist : 30;
    const maxFrequency = Math.max(30, Math.ceil(nyquist / 5) * 5);
    const maxVelocity = result
      ? Math.max(1, Math.ceil(Math.max(...result.velSpectrum) * 1.18 * 2) / 2)
      : 5;
    ctx.font = "10px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 1;
    for (let frequency = 0; frequency <= maxFrequency; frequency += 5) {
      const x = left + frequency / maxFrequency * plotWidth;
      ctx.strokeStyle = "#2a3540";
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + plotHeight);
      ctx.stroke();
      ctx.fillStyle = "#82909d";
      ctx.textAlign = "center";
      ctx.fillText(`${frequency}`, x, height - 11);
    }
    for (let tick = 0; tick <= 4; tick++) {
      const value = maxVelocity * tick / 4;
      const y = top + plotHeight - tick / 4 * plotHeight;
      ctx.strokeStyle = "#29343e";
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(left + plotWidth, y);
      ctx.stroke();
      ctx.fillStyle = "#82909d";
      ctx.textAlign = "right";
      ctx.fillText(value.toFixed(value < 1 ? 1 : 0), left - 7, y);
    }
    if (!result) {
      ctx.fillStyle = "#778693";
      ctx.textAlign = "center";
      ctx.fillText("Start a measurement or replay a CSV file", left + plotWidth / 2, top + plotHeight / 2);
      return;
    }

    ctx.beginPath();
    let started = false;
    for (let i = 1; i < result.freqs.length; i++) {
      const frequency = result.freqs[i];
      if (frequency > maxFrequency) break;
      const x = left + frequency / maxFrequency * plotWidth;
      const y = top + plotHeight - Math.min(result.velSpectrum[i], maxVelocity) / maxVelocity * plotHeight;
      if (!started) {
        ctx.moveTo(x, top + plotHeight);
        ctx.lineTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    if (started) {
      const endX = left + Math.min(nyquist, maxFrequency) / maxFrequency * plotWidth;
      ctx.lineTo(endX, top + plotHeight);
      ctx.closePath();
      const fill = ctx.createLinearGradient(0, top, 0, top + plotHeight);
      fill.addColorStop(0, "#43d2aa4d");
      fill.addColorStop(1, "#43d2aa05");
      ctx.fillStyle = fill;
      ctx.fill();
    }
    ctx.beginPath();
    started = false;
    for (let i = 1; i < result.freqs.length; i++) {
      const frequency = result.freqs[i];
      if (frequency > maxFrequency) break;
      const x = left + frequency / maxFrequency * plotWidth;
      const y = top + plotHeight - Math.min(result.velSpectrum[i], maxVelocity) / maxVelocity * plotHeight;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "#59ddb4";
    ctx.lineWidth = 1.7;
    ctx.stroke();
    for (const peak of result.peaks) {
      if (peak.frequency > maxFrequency) continue;
      const x = left + peak.frequency / maxFrequency * plotWidth;
      const y = top + plotHeight - Math.min(peak.velocity, maxVelocity) / maxVelocity * plotHeight;
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = "#ffd166";
      ctx.fill();
      ctx.strokeStyle = "#172129";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  function drawWaterfall(result) {
    if (!result) return;
    const canvas = el.waterfall;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    if (!canvas.width || !canvas.height) resizeWaterfall();
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const rowHeight = Math.max(1, Math.round(2 * dpr));
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(canvas, 0, 0, canvas.width, Math.max(0, canvas.height - rowHeight));
    const row = ctx.createImageData(canvas.width, rowHeight);
    const maxFrequency = result.nyquist;
    for (let x = 0; x < canvas.width; x++) {
      const frequency = x / Math.max(1, canvas.width - 1) * maxFrequency;
      const bin = Math.min(result.velSpectrum.length - 1, Math.round(frequency / result.sampleRate * BUFFER_SIZE));
      const intensity = Math.min(1, Math.max(0, result.velSpectrum[bin] / 5));
      const color = interpolateViridis(intensity);
      for (let y = 0; y < rowHeight; y++) {
        const offset = (y * canvas.width + x) * 4;
        row.data[offset] = color[0];
        row.data[offset + 1] = color[1];
        row.data[offset + 2] = color[2];
        row.data[offset + 3] = 255;
      }
    }
    ctx.putImageData(row, 0, 0);
  }

  function interpolateViridis(value) {
    const scaled = value * (VIRIDIS.length - 1);
    const index = Math.min(VIRIDIS.length - 2, Math.floor(scaled));
    const mix = scaled - index;
    return VIRIDIS[index].map((channel, i) => Math.round(channel + (VIRIDIS[index + 1][i] - channel) * mix));
  }

  function prepareCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const width = Math.max(1, Math.round(rect.width * dpr));
    const height = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return { ctx: null, width: 0, height: 0 };
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  function resizeWaterfall() {
    const canvas = el.waterfall;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const width = Math.max(1, Math.round(rect.width * dpr));
    const height = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#121920";
        ctx.fillRect(0, 0, width, height);
      }
    }
  }
})();
