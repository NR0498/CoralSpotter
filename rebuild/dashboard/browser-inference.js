'use strict';
// Pipeline steps shared by both modes (CoralSteps) and in-browser ONNX inference (CoralBrowser).
// Mirrors inference_core.py: EXIF orientation, shrink to fit inference_max_size (never enlarge),
// RGB/255, ImageNet mean/std, NCHW float32. Summaries use the same PredictionSummary shape as /predict.

window.CoralSteps = (() => {
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];

  async function decode(file) {
    try {
      return await createImageBitmap(file, { imageOrientation: 'from-image' });
    } catch (_) {
      throw new Error('File is not a readable image');
    }
  }

  function validate(bitmap) {
    if (Math.min(bitmap.width, bitmap.height) < 64) throw new Error('Image sides must be at least 64 pixels');
    if (bitmap.width * bitmap.height > 40_000_000) throw new Error('Image exceeds 40,000,000 pixels');
  }

  function resize(bitmap, maxSize) {
    const [maxW, maxH] = maxSize;
    const scale = Math.min(1, maxW / bitmap.width, maxH / bitmap.height);
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = Object.assign(document.createElement('canvas'), { width, height });
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, width, height);
    return { canvas, width, height, scale };
  }

  function normalize(canvas, mean = MEAN, std = STD) {
    const { width, height } = canvas;
    const rgba = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, width, height).data;
    const plane = width * height;
    const data = new Float32Array(3 * plane);
    const stats = [0, 1, 2].map(() => ({ sum: 0, sq: 0, min: Infinity, max: -Infinity }));
    for (let i = 0; i < plane; i += 1) {
      for (let c = 0; c < 3; c += 1) {
        const v = (rgba[i * 4 + c] / 255 - mean[c]) / std[c];
        data[c * plane + i] = v;
        const s = stats[c];
        s.sum += v; s.sq += v * v;
        if (v < s.min) s.min = v;
        if (v > s.max) s.max = v;
      }
    }
    const channels = stats.map((s) => {
      const m = s.sum / plane;
      return { mean: m, std: Math.sqrt(Math.max(0, s.sq / plane - m * m)), min: s.min, max: s.max };
    });
    return { data, width, height, channels, mean, std };
  }

  // Greyscale picture of one normalised channel (values around -2.5..2.5 mapped to 0..255).
  function channelCanvas(norm, c) {
    const { width, height, data } = norm;
    const canvas = Object.assign(document.createElement('canvas'), { width, height });
    const ctx = canvas.getContext('2d');
    const image = ctx.createImageData(width, height);
    const plane = width * height;
    for (let i = 0; i < plane; i += 1) {
      const v = Math.max(0, Math.min(255, (data[c * plane + i] + 2.5) * 51));
      image.data[i * 4] = v; image.data[i * 4 + 1] = v; image.data[i * 4 + 2] = v; image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    return canvas;
  }

  return { MEAN, STD, decode, validate, resize, normalize, channelCanvas };
})();

window.CoralBrowser = (() => {
  let session = null;
  let bundle = null;
  const LOW_CONFIDENCE = 0.5;

  async function load(base) {
    if (session) return bundle;
    bundle = await (await fetch(`${base}model.json`)).json();
    if (!window.ort) throw new Error('onnxruntime-web failed to load');
    const ortBase = window.CORALSPOTTER_CONFIG && window.CORALSPOTTER_CONFIG.ortBase;
    if (ortBase) ort.env.wasm.wasmPaths = ortBase;   // wasm binaries from the same pinned CDN build
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    session = await ort.InferenceSession.create(`${base}model.onnx`, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    return bundle;
  }

  function modelInfo() {
    return { ...bundle.model, labels: bundle.labels, runtime: 'onnxruntime-web', tta: Boolean(bundle.tta),
      inference_max_size: bundle.inference_max_size, mean: bundle.mean, std: bundle.std };
  }

  async function run(norm) {
    if (!session) throw new Error('Model not loaded');
    const tensor = new ort.Tensor('float32', norm.data, [1, 3, norm.height, norm.width]);
    const outputs = await session.run({ image: tensor });
    return { labels: outputs.labels.data, confidence: outputs.confidence.data };
  }

  // Same fields as inference_core.summarise.
  function summarize(labels, confidence, width, height, inputSize, elapsedSeconds, info) {
    const total = labels.length;
    const counts = new Float64Array(40);
    const confSums = new Float64Array(40);
    let confTotal = 0;
    let low = 0;
    for (let i = 0; i < total; i += 1) {
      counts[labels[i]] += 1;
      confSums[labels[i]] += confidence[i];
      confTotal += confidence[i];
      if (confidence[i] < LOW_CONFIDENCE) low += 1;
    }
    let coral = 0;
    let coralConf = 0;
    info.labels.filter((l) => l.is_coral).forEach((l) => { coral += counts[l.id]; coralConf += confSums[l.id]; });
    const categories = info.labels.filter((l) => counts[l.id] > 0).map((l) => ({
      ...l, area_fraction: counts[l.id] / total, mean_confidence: confSums[l.id] / counts[l.id],
    })).sort((a, b) => b.area_fraction - a.area_fraction);
    const lowFraction = low / total;
    const warnings = [];
    if (!info.release_approved) warnings.push('Model is not release-approved; results are experimental.');
    if (lowFraction > 0.5) warnings.push('Most pixels are low-confidence; the photo may differ from the training data.');
    if (Math.max(inputSize.width, inputSize.height) < 512) warnings.push('Image is small; fine structures may be missed.');
    return {
      schema_version: 1, model: info, input: inputSize,
      output: { width, height, label_encoding: 'raw dataset IDs 1-39' },
      coral_cover_fraction: coral / total, coral_mean_confidence: coral ? coralConf / coral : null,
      mean_confidence: confTotal / total, low_confidence_fraction: lowFraction, low_confidence_threshold: LOW_CONFIDENCE,
      categories, warnings, elapsed_seconds: elapsedSeconds, device: 'browser', runtime: 'onnxruntime-web', contribution: null,
    };
  }

  return { load, modelInfo, run, summarize };
})();
