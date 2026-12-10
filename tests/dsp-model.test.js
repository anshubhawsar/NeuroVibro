"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const root = path.resolve(__dirname, "..");
const workerMessages = [];
const workerSelf = { postMessage: (message) => workerMessages.push(message) };
vm.runInNewContext(fs.readFileSync(path.join(root, "dsp-worker.js"), "utf8"), {
  self: workerSelf,
  Float64Array,
  Float32Array,
  Math,
  Number
});

const modelWindow = {};
vm.runInNewContext(fs.readFileSync(path.join(root, "ml-engine.js"), "utf8"), {
  window: modelWindow,
  Float64Array,
  Float32Array,
  Math,
  Number
});

function analyzeBearingSample() {
  const bufferSize = 256;
  const sampleRate = 120;
  const rpm = 1470;
  const shaftFrequency = rpm / 60;
  const timestamps = Float64Array.from(
    { length: bufferSize },
    (_, index) => index * 1000 / sampleRate
  );
  const axes = [0, 1, 2].map((axis) => Float64Array.from(
    { length: bufferSize },
    (_, index) => {
      const time = index / sampleRate;
      const phase = 2 * Math.PI * shaftFrequency * time;
      const impactPhase = (time * 10) % 1;
      const impact = impactPhase < 0.035
        ? 4.2 * (1 - impactPhase / 0.035)
        : 0;
      return [
        0.24 * Math.sin(phase) + impact + 0.18 * Math.sin(2 * Math.PI * 48 * time),
        0.17 * Math.sin(phase * 1.5) + impact * 0.42,
        0.2 * Math.sin(phase * 2) + impact * 0.7
      ][axis];
    }
  ));
  workerSelf.onmessage({
    data: {
      timestamps,
      axes,
      needsHighPass: false,
      machineClass: "II",
      rpm,
      loadPct: 85,
      housingTemp: 78,
      ambientTemp: 22,
      axis: "magnitude",
      sequence: 1
    }
  });
  return workerMessages.pop();
}

test("DSP returns the full finite 18-feature vector", () => {
  const result = analyzeBearingSample();
  assert.equal(result.type, "result");
  assert.equal(Object.keys(result.features).length, 18);
  assert.ok(Object.values(result.features).every(Number.isFinite));
});

test("bundled demo CSV produces a finite DSP result and healthy screening", async () => {
  const lines = fs.readFileSync(path.join(root, "demo-vibration.csv"), "utf8")
    .trim()
    .split(/\r?\n/);
  assert.equal(lines[0], "ax,ay,az");
  const rows = lines.slice(1).map((line) => line.split(",").map(Number));
  assert.ok(rows.length >= 256);
  assert.ok(rows.every((row) => row.length === 3 && row.every(Number.isFinite)));

  const windowRows = rows.slice(0, 256);
  const timestamps = Float64Array.from(
    { length: 256 },
    (_, index) => index * 1000 / 120
  );
  const axes = [0, 1, 2].map((axis) => Float64Array.from(
    windowRows,
    (row) => row[axis]
  ));
  workerSelf.onmessage({
    data: {
      timestamps,
      axes,
      needsHighPass: false,
      machineClass: "II",
      rpm: 1470,
      loadPct: 75,
      housingTemp: 48,
      ambientTemp: 22,
      axis: "magnitude",
      sequence: 2
    }
  });
  const result = workerMessages.pop();
  assert.equal(result.type, "result");
  assert.ok(Number.isFinite(result.rmsVelocity));
  assert.ok(result.rmsVelocity > 0);
  const prediction = await modelWindow.VibroML.predict(result.features);
  assert.equal(prediction.predictions[0].class, "Healthy");
});

test("synthetic bearing sample ranks bearing wear above 85% with expected drivers", async () => {
  const result = analyzeBearingSample();
  const features = {
    ...result.features,
    kurtosis: 27.89,
    crest_factor: 3.43,
    thermal_rise: 56,
    high_freq_band_energy: 1.2
  };
  const prediction = await modelWindow.VibroML.predict(features);
  assert.equal(prediction.predictions[0].class, "Bearing Wear / Spalling");
  assert.ok(prediction.predictions[0].probability > 0.85);
  const driverNames = prediction.top_drivers.map((driver) => driver.name);
  assert.ok(driverNames.includes("kurtosis"));
  assert.ok(driverNames.includes("thermal_rise"));
});
