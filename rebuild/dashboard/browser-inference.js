'use strict';
// In-browser CoralSpotter inference with onnxruntime-web (used by the static/Vercel build).
// Mirrors inference_core.py: EXIF orientation, shrink to fit inference_max_size (never enlarge),
// RGB/255, ImageNet mean/std, NCHW float32. Returns the same PredictionSummary shape as /predict.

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
    return { ...bundle.model, labels: bundle.labels, runtime: 'onnxruntime-web', tta: Boolean(bundle.tta) };
  }

  async function decode(file) {
    try {
      return await createImageBitmap(file, { imageOrientation: 'from-image' });
    } catch (_) {
      throw new Error('File is not a readable image');
    }
  }

  function toTensor(bitmap) {
    const [maxW, maxH] = bundle.inference_max_size;
    const scale = Math.min(1, maxW / bitmap.width, maxH / bitmap.height);
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = Object.assign(document.createElement('canvas'), { width, height });
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, width, height);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    const plane = width * height;
    const data = new Float32Array(3 * plane);
    const [m0, m1, m2] = bundle.mean;
    const [s0, s1, s2] = bundle.std;
    for (let i = 0; i < plane; i += 1) {
      data[i] = (rgba[i * 4] / 255 - m0) / s0;
      data[plane + i] = (rgba[i * 4 + 1] / 255 - m1) / s1;
      data[2 * plane + i] = (rgba[i * 4 + 2] / 255 - m2) / s2;
    }
    return { tensor: new ort.Tensor('float32', data, [1, 3, height, width]), width, height };
  }

  function imageURL(width, height, fill) {
    const canvas = Object.assign(document.createElement('canvas'), { width, height });
    const ctx = canvas.getContext('2d');
    const image = ctx.createImageData(width, height);
    fill(image.data);
    ctx.putImageData(image, 0, 0);
    return canvas.toDataURL('image/png');
  }

  async function predict(file) {
    const started = performance.now();
    if (!session) throw new Error('Model not loaded');
    const bitmap = await decode(file);
    if (Math.min(bitmap.width, bitmap.height) < 64) throw new Error('Image sides must be at least 64 pixels');
    if (bitmap.width * bitmap.height > 40_000_000) throw new Error('Image exceeds 40,000,000 pixels');
    const { tensor, width, height } = toTensor(bitmap);
    const outputs = await session.run({ image: tensor });
    const labels = outputs.labels.data;        // Uint8Array, raw IDs 1-39
    const confidence = outputs.confidence.data; // Float32Array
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
    const coralIds = new Set(bundle.labels.filter((l) => l.is_coral).map((l) => l.id));
    let coral = 0;
    let coralConf = 0;
    coralIds.forEach((id) => { coral += counts[id]; coralConf += confSums[id]; });
    const categories = bundle.labels.filter((l) => counts[l.id] > 0).map((l) => ({
      ...l, area_fraction: counts[l.id] / total, mean_confidence: confSums[l.id] / counts[l.id],
    })).sort((a, b) => b.area_fraction - a.area_fraction);
    const lowFraction = low / total;
    const warnings = [];
    if (!bundle.model.release_approved) warnings.push('Model is not release-approved; results are experimental.');
    if (lowFraction > 0.5) warnings.push('Most pixels are low-confidence; the photo may differ from the training data.');
    if (Math.max(bitmap.width, bitmap.height) < 512) warnings.push('Image is small; fine structures may be missed.');
    const palette = new Uint8Array(40 * 3);
    bundle.labels.forEach((l) => palette.set(l.color, l.id * 3));
    const images = {
      mask: imageURL(width, height, (px) => {
        for (let i = 0; i < total; i += 1) { px.set(palette.subarray(labels[i] * 3, labels[i] * 3 + 3), i * 4); px[i * 4 + 3] = 255; }
      }),
      confidence: imageURL(width, height, (px) => {
        for (let i = 0; i < total; i += 1) { const v = Math.round(confidence[i] * 255); px[i * 4] = v; px[i * 4 + 1] = v; px[i * 4 + 2] = v; px[i * 4 + 3] = 255; }
      }),
    };
    return {
      schema_version: 1, model: modelInfo(),
      input: { width: bitmap.width, height: bitmap.height },
      output: { width, height, label_encoding: 'raw dataset IDs 1-39' },
      coral_cover_fraction: coral / total,
      coral_mean_confidence: coral ? coralConf / coral : null,
      mean_confidence: confTotal / total,
      low_confidence_fraction: lowFraction, low_confidence_threshold: LOW_CONFIDENCE,
      categories, warnings,
      elapsed_seconds: (performance.now() - started) / 1000,
      device: 'browser', runtime: 'onnxruntime-web',
      filename: file.name, contribution: null, images,
    };
  }

  return { load, predict, modelInfo };
})();
