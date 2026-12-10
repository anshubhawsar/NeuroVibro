"use strict";

(() => {
  const CLASS_NAMES = [
    "Healthy",
    "Rotor Unbalance",
    "Shaft Misalignment",
    "Bearing Wear / Spalling",
    "Mechanical Looseness",
    "Cavitation / Belt Instability"
  ];
  const FEATURE_NAMES = [
    "vel_rms_x", "vel_rms_y", "vel_rms_z", "vel_rms_total", "accel_peak",
    "crest_factor", "kurtosis", "skewness", "amp_1x", "amp_2x", "amp_3x",
    "harmonic_ratio_2x_1x", "sub_sync_energy", "high_freq_band_energy",
    "spectral_entropy", "load_normalized_vel", "thermal_rise", "axial_to_radial_ratio"
  ];
  const DISPLAY_NAMES = {
    vel_rms_x: "X-axis velocity",
    vel_rms_y: "Y-axis velocity",
    vel_rms_z: "Axial velocity",
    vel_rms_total: "Total velocity",
    accel_peak: "Acceleration peak",
    crest_factor: "Crest factor",
    kurtosis: "Kurtosis",
    skewness: "Skewness",
    amp_1x: "1× running-speed amplitude",
    amp_2x: "2× running-speed amplitude",
    amp_3x: "3× running-speed amplitude",
    harmonic_ratio_2x_1x: "2× / 1× harmonic ratio",
    sub_sync_energy: "Sub-synchronous energy",
    high_freq_band_energy: "High-frequency energy",
    spectral_entropy: "Spectral entropy",
    load_normalized_vel: "Load-normalized velocity",
    thermal_rise: "Thermal rise",
    axial_to_radial_ratio: "Axial / radial ratio"
  };
  const HEALTHY_BASELINE = {
    vel_rms_x: 0.3,
    vel_rms_y: 0.3,
    vel_rms_z: 0.2,
    vel_rms_total: 0.6,
    accel_peak: 0.8,
    crest_factor: 2.2,
    kurtosis: 3,
    skewness: 0,
    amp_1x: 0.2,
    amp_2x: 0.08,
    amp_3x: 0.05,
    harmonic_ratio_2x_1x: 0.35,
    sub_sync_energy: 0.05,
    high_freq_band_energy: 0.1,
    spectral_entropy: 0.35,
    load_normalized_vel: 0.8,
    thermal_rise: 15,
    axial_to_radial_ratio: 0.5
  };
  let classifierSession = null;
  let anomalySession = null;
  let config = null;
  let modelState = "Local heuristic screening";

  async function loadModels() {
    if (!window.ort || typeof window.ort.InferenceSession !== "function") {
      modelState = "Local heuristic screening · ONNX Runtime unavailable";
      return modelState;
    }
    try {
      const response = await fetch("./ml_pipeline/artifacts/feature_config.json");
      if (response.status === 404) {
        modelState = "Local heuristic screening · run the training script to enable ONNX models";
        return modelState;
      }
      if (!response.ok) throw new Error(`Feature configuration request failed (${response.status}).`);
      config = await response.json();
      const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      classifierSession = await window.ort.InferenceSession.create(
        "./ml_pipeline/artifacts/fault_classifier.onnx", options
      );
      anomalySession = await window.ort.InferenceSession.create(
        "./ml_pipeline/artifacts/anomaly_detector.onnx", options
      );
      modelState = "Exported ONNX models loaded";
    } catch (error) {
      classifierSession = null;
      anomalySession = null;
      modelState = `Local heuristic screening · ${error.message}`;
    }
    return modelState;
  }

  async function predict(features) {
    if (classifierSession && anomalySession && config) {
      return predictOnnx(features);
    }
    return predictLocally(features);
  }

  async function predictOnnx(features) {
    const vector = config.feature_names.map((name, index) => {
      const value = Number(features[name]) || 0;
      return (value - config.scaler_mean[index]) / (config.scaler_scale[index] || 1);
    });
    const tensor = new window.ort.Tensor("float32", Float32Array.from(vector), [1, vector.length]);
    const classifierInput = classifierSession.inputNames[0];
    const anomalyInput = anomalySession.inputNames[0];
    const [classifierOutput, anomalyOutput] = await Promise.all([
      classifierSession.run({ [classifierInput]: tensor }),
      anomalySession.run({ [anomalyInput]: tensor })
    ]);
    const rawProbabilities = readProbabilities(classifierOutput, config.class_labels);
    const temperature = Math.max(0.5, Number(config.calibration_temperature) || 1);
    const calibrated = softmax(rawProbabilities.map((item) =>
      Math.log(Math.max(item.probability, 1e-8)) / temperature
    ));
    const probabilities = rawProbabilities.map((item, index) => ({
      class: item.class,
      probability: calibrated[index]
    }));
    const anomalyRaw = readAnomaly(anomalyOutput, anomalySession.outputNames);
    const normalized = normalizeProbabilities(probabilities);
    return {
      predictions: normalized,
      anomaly_score: Math.round(clamp(0.5 - anomalyRaw, 0, 1) * 100),
      top_drivers: explain(features, normalized[0].class)
    };
  }

  function readProbabilities(output, labels) {
    const probabilityOutput = Object.values(output).find((item) => item && item.data && item.data.length >= labels.length);
    if (!probabilityOutput) throw new Error("Classifier output did not contain class probabilities.");
    const values = Array.from(probabilityOutput.data).slice(0, labels.length);
    return values.map((probability, index) => ({ class: labels[index], probability }));
  }

  function readAnomaly(output, outputNames) {
    const entries = Object.entries(output);
    const namedScore = entries.find(([name], index) =>
      /score|decision/i.test(name) || /score|decision/i.test(outputNames[index] || "")
    );
    const scalar = namedScore || entries.find(([, item]) =>
      item && item.data && item.data.length === 1 && item.data instanceof Float32Array
    );
    if (!scalar || !scalar[1].data || !scalar[1].data.length) {
      throw new Error("Anomaly model output did not contain a decision score.");
    }
    return Number(scalar[1].data[0]);
  }

  function predictLocally(features) {
    const scores = scoreFeatures(features);
    const probabilities = softmax(scores);
    const predictions = CLASS_NAMES.map((name, index) => ({
      class: name,
      probability: probabilities[index]
    })).sort((left, right) => right.probability - left.probability);
    const anomaly = clamp(
      0.09 + Math.max(0, finite(features.vel_rms_total) - 1.2) * 0.055 +
      Math.max(0, finite(features.kurtosis) - 3) * 0.065 +
      Math.max(0, finite(features.thermal_rise) - 20) * 0.004,
      0.02,
      0.99
    );
    return {
      predictions,
      anomaly_score: Math.round(anomaly * 100),
      top_drivers: explain(features, predictions[0].class)
    };
  }

  function scoreFeatures(features) {
    const kurtosis = finite(features.kurtosis);
    const crest = finite(features.crest_factor);
    const high = finite(features.high_freq_band_energy);
    const thermal = finite(features.thermal_rise);
    const harmonic = finite(features.harmonic_ratio_2x_1x);
    const axial = finite(features.axial_to_radial_ratio);
    const third = finite(features.amp_3x);
    const first = finite(features.amp_1x);
    const subSync = finite(features.sub_sync_energy);
    const entropy = finite(features.spectral_entropy);
    const total = finite(features.vel_rms_total);
    const normalized = finite(features.load_normalized_vel);
    return [
      2.2 - Math.max(0, total - 1) * 0.35 - Math.max(0, kurtosis - 3.2) * 0.9 -
        Math.max(0, harmonic - 0.55) * 1.2 - Math.max(0, axial - 0.7) * 0.7,
      -0.5 + Math.min(first, 8) * 0.43 - Math.max(0, harmonic - 0.8) * 0.4,
      -0.6 + Math.max(0, harmonic - 0.55) * 1.8 + Math.max(0, axial - 0.55) * 1.35,
      -1.4 + Math.max(0, kurtosis - 3.5) * 2.4 + Math.max(0, crest - 3) * 0.9 +
        Math.max(0, high) * 0.25 + Math.max(0, thermal - 18) * 0.06,
      -0.9 + Math.max(0, harmonic - 0.65) * 0.7 + Math.max(0, third - 0.3) * 0.9 +
        Math.max(0, entropy - 0.55) * 2.2,
      -0.9 + Math.max(0, subSync) * 1.1 + Math.max(0, entropy - 0.55) * 1.7 +
        Math.max(0, normalized - 1.5) * 0.2 - Math.max(0, kurtosis - 4.5) * 3
    ];
  }

  function explain(features, targetClass) {
    const baseScores = scoreFeatures(features);
    const targetIndex = Math.max(0, CLASS_NAMES.indexOf(targetClass));
    const baseScore = baseScores[targetIndex];
    const impacts = FEATURE_NAMES.map((name) => {
      const original = finite(features[name]);
      const perturbed = { ...features, [name]: HEALTHY_BASELINE[name] };
      const change = baseScore - scoreFeatures(perturbed)[targetIndex];
      return {
        name,
        label: DISPLAY_NAMES[name],
        value: original,
        impact: change
      };
    }).sort((left, right) => right.impact - left.impact).filter((driver) => driver.impact > 0).slice(0, 4);
    const strongestImpact = impacts.length ? impacts[0].impact : 0;
    return impacts.map((driver) => {
      const contribution = strongestImpact > 0 ? driver.impact / strongestImpact * 100 : 0;
      return {
        ...driver,
        contribution,
        description: `${driver.label} = ${driver.value.toFixed(2)} → +${contribution.toFixed(1)}% relative model sensitivity for ${targetClass}`
      };
    });
  }

  function normalizeProbabilities(probabilities) {
    const mapped = Array.isArray(probabilities)
      ? probabilities.map((item, index) => ({
        class: String(item.class == null ? CLASS_NAMES[index] : item.class),
        probability: Math.max(0, Number(item.probability) || 0)
      }))
      : Object.entries(probabilities).map(([name, value]) => ({
        class: name,
        probability: Math.max(0, Number(value) || 0)
      }));
    const sum = mapped.reduce((total, item) => total + item.probability, 0) || 1;
    return mapped.map((item) => ({ ...item, probability: item.probability / sum }))
      .sort((left, right) => right.probability - left.probability);
  }

  function softmax(scores) {
    const maxScore = Math.max(...scores);
    const exponentials = scores.map((score) => Math.exp(score - maxScore));
    const sum = exponentials.reduce((total, value) => total + value, 0);
    return exponentials.map((value) => value / sum);
  }

  function finite(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number : 0;
  }

  function clamp(value, minimum, maximum) {
    return Math.min(maximum, Math.max(minimum, value));
  }

  window.VibroML = { loadModels, predict, get modelState() { return modelState; }, featureNames: FEATURE_NAMES };
})();
