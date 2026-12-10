"use strict";

const BUFFER_SIZE = 256;
const MIN_FREQUENCY = 3;
const FEATURE_NAMES = [
  "vel_rms_x", "vel_rms_y", "vel_rms_z", "vel_rms_total", "accel_peak",
  "crest_factor", "kurtosis", "skewness", "amp_1x", "amp_2x", "amp_3x",
  "harmonic_ratio_2x_1x", "sub_sync_energy", "high_freq_band_energy",
  "spectral_entropy", "load_normalized_vel", "thermal_rise", "axial_to_radial_ratio"
];
const ISO_LIMITS = {
  I: [0.71, 1.8, 4.5],
  II: [1.12, 2.8, 7.1],
  III: [1.8, 4.5, 11.2],
  IV: [2.8, 7.1, 18]
};

self.onmessage = function (event) {
  const data = event.data;
  const { timestamps, needsHighPass, machineClass, sequence } = data;
  const sourceAxes = data.axes || [data.values, data.values, data.values];
  if (!(timestamps instanceof Float64Array) || timestamps.length !== BUFFER_SIZE ||
      sourceAxes.length !== 3 || sourceAxes.some((axis) => !(axis instanceof Float64Array) || axis.length !== BUFFER_SIZE)) {
    self.postMessage({ type: "error", message: "DSP received an invalid tri-axial sample window." });
    return;
  }
  const elapsed = timestamps[timestamps.length - 1] - timestamps[0];
  if (!(elapsed > 0) || !Number.isFinite(elapsed)) {
    self.postMessage({ type: "error", message: "Sample timestamps are not increasing." });
    return;
  }

  const sampleIntervalMs = elapsed / (BUFFER_SIZE - 1);
  const sampleRate = 1000 / sampleIntervalMs;
  const axes = sourceAxes.map((values) => conditionAxis(timestamps, values, sampleIntervalMs, needsHighPass));
  const axisSpectra = axes.map((axis) => makeSpectrum(axis, sampleRate));
  const selectedAxis = data.axis === "x" ? 0 : data.axis === "y" ? 1 : data.axis === "z" ? 2 : -1;
  const displaySignal = selectedAxis < 0
    ? axes[0].map((value, i) => Math.hypot(value, axes[1][i], axes[2][i]) / Math.sqrt(3))
    : axes[selectedAxis];
  const displaySpectrum = makeSpectrum(displaySignal, sampleRate);
  const binCount = BUFFER_SIZE / 2;
  const freqs = new Float32Array(binCount);
  const velSpectrum = new Float32Array(binCount);
  const rmsAxes = axisSpectra.map((spectrum) => spectrum.velocityRms);
  for (let k = 0; k < binCount; k++) {
    freqs[k] = displaySpectrum.frequency[k];
    velSpectrum[k] = displaySpectrum.velocity[k];
  }

  const rmsVelocity = displaySpectrum.velocityRms;
  const totalVelocityRms = Math.hypot(rmsAxes[0], rmsAxes[1], rmsAxes[2]);
  const rpm = clamp(Number(data.rpm) || 1470, 300, 3600);
  const loadPct = clamp(Number(data.loadPct) || 75, 10, 120);
  const housingTemp = finiteOr(data.housingTemp, 48);
  const ambientTemp = finiteOr(data.ambientTemp, 22);
  const peaks = extractPeaks(freqs, velSpectrum);
  const features = extractFeatures({
    axes, axisSpectra, freqs, sampleRate, rmsAxes, totalVelocityRms, rpm, loadPct,
    housingTemp, ambientTemp
  });
  const thresholds = ISO_LIMITS[machineClass] || ISO_LIMITS.II;
  const zone = rmsVelocity < thresholds[0] ? "A"
    : rmsVelocity < thresholds[1] ? "B"
      : rmsVelocity < thresholds[2] ? "C" : "D";

  self.postMessage({
    type: "result",
    sequence,
    sampleRate,
    nyquist: sampleRate / 2,
    rmsVelocity,
    totalVelocityRms,
    rmsAxes,
    zone,
    peaks,
    freqs,
    velSpectrum,
    features,
    featureNames: FEATURE_NAMES,
    activeBins: axisSpectra[0].activeBins
  }, [freqs.buffer, velSpectrum.buffer]);
};

function conditionAxis(timestamps, values, sampleIntervalMs, needsHighPass) {
  const uniform = new Float64Array(BUFFER_SIZE);
  let right = 1;
  for (let i = 0; i < BUFFER_SIZE; i++) {
    const targetTime = timestamps[0] + sampleIntervalMs * i;
    while (right < BUFFER_SIZE - 1 && timestamps[right] < targetTime) right++;
    const left = right - 1;
    const span = timestamps[right] - timestamps[left];
    const fraction = span > 0 ? (targetTime - timestamps[left]) / span : 0;
    uniform[i] = values[left] + (values[right] - values[left]) * fraction;
  }
  const filtered = new Float64Array(BUFFER_SIZE);
  if (needsHighPass) {
    const rc = 1 / (2 * Math.PI * 2);
    const alpha = rc / (rc + sampleIntervalMs / 1000);
    let previousInput = uniform[0];
    let previousOutput = 0;
    for (let i = 1; i < BUFFER_SIZE; i++) {
      filtered[i] = alpha * (previousOutput + uniform[i] - previousInput);
      previousInput = uniform[i];
      previousOutput = filtered[i];
    }
  } else {
    const mean = uniform.reduce((sum, value) => sum + value, 0) / BUFFER_SIZE;
    for (let i = 0; i < BUFFER_SIZE; i++) filtered[i] = uniform[i] - mean;
  }
  return filtered;
}

function makeSpectrum(signal, sampleRate) {
  const re = new Float64Array(BUFFER_SIZE);
  const im = new Float64Array(BUFFER_SIZE);
  for (let i = 0; i < BUFFER_SIZE; i++) {
    re[i] = signal[i] * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (BUFFER_SIZE - 1)));
  }
  radix2Fft(re, im);
  const frequency = new Float32Array(BUFFER_SIZE / 2);
  const velocity = new Float32Array(BUFFER_SIZE / 2);
  const acceleration = new Float32Array(BUFFER_SIZE / 2);
  let velocityPower = 0;
  let activeBins = 0;
  for (let k = 0; k < frequency.length; k++) {
    const hz = k * sampleRate / BUFFER_SIZE;
    frequency[k] = hz;
    if (k === 0 || hz < MIN_FREQUENCY) continue;
    const accelerationPeak = (4 / BUFFER_SIZE) * Math.hypot(re[k], im[k]);
    acceleration[k] = accelerationPeak;
    velocity[k] = accelerationPeak * 1000 / (2 * Math.PI * hz);
    velocityPower += velocity[k] * velocity[k] / 2;
    activeBins++;
  }
  return { frequency, velocity, acceleration, velocityRms: Math.sqrt(velocityPower), activeBins };
}

function extractFeatures(context) {
  const { axes, axisSpectra, freqs, sampleRate, rmsAxes, totalVelocityRms, rpm, loadPct,
    housingTemp, ambientTemp } = context;
  const magnitude = new Float64Array(BUFFER_SIZE);
  let accelPeak = 0;
  let magnitudeMean = 0;
  for (let i = 0; i < BUFFER_SIZE; i++) {
    magnitude[i] = Math.hypot(axes[0][i], axes[1][i], axes[2][i]);
    magnitudeMean += magnitude[i];
    accelPeak = Math.max(accelPeak, Math.abs(magnitude[i]));
  }
  magnitudeMean /= BUFFER_SIZE;
  let second = 0;
  let third = 0;
  let fourth = 0;
  for (const value of magnitude) {
    const centered = value - magnitudeMean;
    const squared = centered * centered;
    second += squared;
    third += squared * centered;
    fourth += squared * squared;
  }
  second /= BUFFER_SIZE;
  third /= BUFFER_SIZE;
  fourth /= BUFFER_SIZE;
  const standardDeviation = Math.sqrt(second);
  const rmsAcceleration = Math.sqrt(second + magnitudeMean * magnitudeMean);
  const kurtosis = second > 1e-12 ? fourth / (second * second) : 0;
  const skewness = second > 1e-12 ? third / Math.pow(second, 1.5) : 0;
  const accelTotalSpectrum = combineSpectra(axisSpectra, "acceleration");
  const velocityTotalSpectrum = combineSpectra(axisSpectra, "velocity");
  const binWidth = sampleRate / BUFFER_SIZE;
  const harmonicAmplitudes = [1, 2, 3].map((order) => {
    const target = rpm / 60 * order;
    const tolerance = Math.max(target * 0.05, binWidth);
    let peak = 0;
    for (let k = 1; k < freqs.length; k++) {
      if (Math.abs(freqs[k] - target) <= tolerance) peak = Math.max(peak, velocityTotalSpectrum[k]);
    }
    return peak;
  });
  let subSyncPower = 0;
  let highFrequencyPower = 0;
  let totalPower = 0;
  let spectralEntropy = 0;
  const highBandStart = Math.min(100, sampleRate * 0.25);
  for (let k = 1; k < freqs.length; k++) {
    const frequency = freqs[k];
    const velocityPower = velocityTotalSpectrum[k] * velocityTotalSpectrum[k];
    const accelerationPower = accelTotalSpectrum[k] * accelTotalSpectrum[k];
    if (frequency >= 0.3 * rpm / 60 && frequency <= 0.55 * rpm / 60) subSyncPower += velocityPower;
    if (frequency >= highBandStart) highFrequencyPower += accelerationPower;
    if (frequency >= MIN_FREQUENCY) totalPower += velocityPower;
  }
  if (totalPower > 0) {
    for (let k = 1; k < freqs.length; k++) {
      if (freqs[k] < MIN_FREQUENCY) continue;
      const power = velocityTotalSpectrum[k] * velocityTotalSpectrum[k];
      if (power > 0) {
        const probability = power / totalPower;
        spectralEntropy -= probability * Math.log(probability);
      }
    }
    spectralEntropy /= Math.log(Math.max(2, axisSpectra[0].activeBins));
  }
  return {
    vel_rms_x: rmsAxes[0],
    vel_rms_y: rmsAxes[1],
    vel_rms_z: rmsAxes[2],
    vel_rms_total: totalVelocityRms,
    accel_peak: accelPeak,
    crest_factor: rmsAcceleration > 1e-9 ? accelPeak / rmsAcceleration : 0,
    kurtosis: Number.isFinite(kurtosis) ? kurtosis : 0,
    skewness: Number.isFinite(skewness) ? skewness : 0,
    amp_1x: harmonicAmplitudes[0],
    amp_2x: harmonicAmplitudes[1],
    amp_3x: harmonicAmplitudes[2],
    harmonic_ratio_2x_1x: harmonicAmplitudes[1] / (harmonicAmplitudes[0] + 1e-6),
    sub_sync_energy: Math.sqrt(subSyncPower),
    high_freq_band_energy: Math.sqrt(highFrequencyPower),
    spectral_entropy: clamp(spectralEntropy, 0, 1),
    load_normalized_vel: totalVelocityRms / Math.max(loadPct / 100, 0.1),
    thermal_rise: housingTemp - ambientTemp,
    axial_to_radial_ratio: rmsAxes[2] / (Math.hypot(rmsAxes[0], rmsAxes[1]) + 1e-6)
  };
}

function combineSpectra(spectra, field) {
  const output = new Float64Array(spectra[0][field].length);
  for (let k = 0; k < output.length; k++) {
    for (const spectrum of spectra) output[k] += spectrum[field][k] * spectrum[field][k];
    output[k] = Math.sqrt(output[k]);
  }
  return output;
}

function radix2Fft(re, im) {
  const n = re.length;
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      let temp = re[i];
      re[i] = re[j];
      re[j] = temp;
      temp = im[i];
      im[i] = im[j];
      im[j] = temp;
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const angle = -2 * Math.PI / size;
    const stepRe = Math.cos(angle);
    const stepIm = Math.sin(angle);
    for (let start = 0; start < n; start += size) {
      let twiddleRe = 1;
      let twiddleIm = 0;
      for (let offset = 0; offset < half; offset++) {
        const even = start + offset;
        const odd = even + half;
        const oddRe = re[odd] * twiddleRe - im[odd] * twiddleIm;
        const oddIm = re[odd] * twiddleIm + im[odd] * twiddleRe;
        re[odd] = re[even] - oddRe;
        im[odd] = im[even] - oddIm;
        re[even] += oddRe;
        im[even] += oddIm;
        const nextRe = twiddleRe * stepRe - twiddleIm * stepIm;
        twiddleIm = twiddleRe * stepIm + twiddleIm * stepRe;
        twiddleRe = nextRe;
      }
    }
  }
}

function extractPeaks(freqs, spectrum) {
  const candidates = [];
  for (let k = 2; k < spectrum.length - 1; k++) {
    if (freqs[k] < MIN_FREQUENCY) continue;
    if (spectrum[k] > 0 && spectrum[k] >= spectrum[k - 1] && spectrum[k] > spectrum[k + 1]) {
      candidates.push({ frequency: freqs[k], velocity: spectrum[k] });
    }
  }
  candidates.sort((a, b) => b.velocity - a.velocity);
  const strongestFrequency = candidates.length ? candidates[0].frequency : 0;
  return candidates.slice(0, 4).map((peak, index) => {
    const ratio = strongestFrequency > 0 ? peak.frequency / strongestFrequency : 0;
    let diagnostic = "Non-synchronous / Structural Resonance";
    if (index === 0) diagnostic = "Primary spectral peak";
    else if (Math.abs(ratio - 2) < 0.08) diagnostic = "2× Harmonic (Shaft Misalignment)";
    else if (Math.abs(ratio - 3) < 0.10 || Math.abs(ratio - 4) < 0.12) diagnostic = "3×/4× Harmonic (Mechanical Looseness)";
    else if (ratio < 0.60) diagnostic = "Sub-harmonic (Belt Whip / Oil Whirl / Rub)";
    return {
      frequency: peak.frequency,
      rpm: Math.round(peak.frequency * 60),
      velocity: peak.velocity,
      diagnostic
    };
  });
}

function finiteOr(value, fallback) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function clamp(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, value));
}
