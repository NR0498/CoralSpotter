'use strict';
// Analyze: the live pipeline timeline (decode -> resize -> normalise -> model -> probabilities -> labels -> annotate),
// the annotated field notes, feedback and (server mode) mask correction.

const STAGES = [
  ['decode', 'Read the photo', 'The file is decoded and turned upright using the camera’s rotation tag, so phone photos are not sideways.'],
  ['resize', 'Resize for the model', 'The network was trained on photos at most 1024×512, so the photo is shrunk to fit while keeping its shape.'],
  ['normalise', 'Normalise the colours', 'Each colour channel is shifted and scaled to the statistics the network saw during training (ImageNet). Shown: red, green and blue after normalising.'],
  ['model', 'Run the network', 'DeepLabV3 scores all 39 categories for every pixel. With test-time augmentation it also looks at the mirrored photo and averages both views.'],
  ['probabilities', 'Turn scores into probabilities', 'Softmax turns the 39 scores per pixel into probabilities. Brighter means the model is more sure about its top choice.'],
  ['labels', 'Label every pixel', 'Each pixel takes its most likely category, painted in the official Coralscapes colours.'],
  ['annotate', 'Annotated field notes', 'Regions are outlined and numbered; the legend explains what each category is and how much of the photo it covers.'],
];
const PAUSE_MS = 140;   // display pacing only; the times shown are measured compute times
const ALWAYS_MARK = new Set([1, 10]);   // seagrass and algae-covered substrate get a marker whenever present

const run = { token: 0, labels: null, original: null, confidence: null, width: 0, height: 0, photo: null, result: null,
  anchors: [], focus: null, rating: null, editing: false, undo: [], painting: false, frame: 0 };
const pause = () => new Promise((resolve) => setTimeout(resolve, PAUSE_MS));
const nextPaint = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));

function stageCard(key) { return $(`.stage[data-stage="${key}"]`); }
function setStage(key, state, { status, tech, visual } = {}) {
  const card = stageCard(key);
  card.dataset.state = state;
  if (status !== undefined) $('.status', card).textContent = status;
  if (tech !== undefined) $('.tech', card).textContent = tech;
  if (visual !== undefined) {
    const box = $('.visual', card);
    box.replaceChildren(...(Array.isArray(visual) ? visual : [visual]));
  }
}
function buildTimeline() {
  $('#timeline').innerHTML = STAGES.map(([key, title, text], i) => `
    <article class="stage" data-stage="${key}" data-state="pending">
      <div class="dot">${i + 1}</div>
      <div class="stagecard">
        <div class="stagehead"><h3>${esc(title)}</h3><span class="status">waiting</span></div>
        ${key === 'annotate' ? '<div id="annotate-body" hidden></div>' : `
        <div class="stagegrid">
          <div class="stagecopy"><p class="muted">${esc(text)}</p><div class="tech">—</div></div>
          <div class="visual"></div>
        </div>`}
      </div>
    </article>`).join('');
  $('#timeline').hidden = false;
}
function copyCanvas(source, title) {
  const canvas = Object.assign(document.createElement('canvas'), { width: source.width, height: source.height });
  canvas.getContext('2d').drawImage(source, 0, 0);
  if (title) canvas.title = title;
  return canvas;
}
function figure(canvas, caption) {
  const fig = document.createElement('figure');
  fig.append(canvas);
  if (caption) fig.append(Object.assign(document.createElement('figcaption'), { textContent: caption }));
  return fig;
}

// ---------- rendering helpers ----------
function confidenceCanvas(confidence, width, height) {
  const canvas = Object.assign(document.createElement('canvas'), { width, height });
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(width, height);
  const stops = [[0, [36, 52, 44]], [0.5, [43, 112, 82]], [0.8, [128, 176, 96]], [1, [240, 206, 72]]];   // ink -> reef green -> sun
  for (let i = 0; i < confidence.length; i += 1) {
    const v = confidence[i];
    let k = 1;
    while (k < stops.length - 1 && v > stops[k][0]) k += 1;
    const [a, ca] = stops[k - 1];
    const [b, cb] = stops[k];
    const f = Math.max(0, Math.min(1, (v - a) / (b - a)));
    image.data.set([ca[0] + (cb[0] - ca[0]) * f, ca[1] + (cb[1] - ca[1]) * f, ca[2] + (cb[2] - ca[2]) * f, 255], i * 4);
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}
function maskCanvas(labelValues, width, height) {
  const canvas = Object.assign(document.createElement('canvas'), { width, height });
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(width, height);
  const lut = paletteLUT(255);
  for (let i = 0; i < labelValues.length; i += 1) image.data.set(lut.subarray(labelValues[i] * 4, labelValues[i] * 4 + 4), i * 4);
  ctx.putImageData(image, 0, 0);
  return canvas;
}
function paletteLUT(alpha) {
  const lut = new Uint8ClampedArray(40 * 4);
  labels.forEach((l) => lut.set([...l.color, alpha], l.id * 4));   // id 0 (unlabelled) stays transparent
  return lut;
}

// Marker positions: the densest cell of each category on a coarse grid, kept apart from other markers.
function findAnchors(labelValues, width, height, ids, minGap) {
  const cell = Math.max(4, Math.round(width / 96));
  const gw = Math.ceil(width / cell);
  const gh = Math.ceil(height / cell);
  const grids = new Map(ids.map((id) => [id, new Float32Array(gw * gh)]));
  for (let y = 0; y < height; y += 1) {
    const row = Math.floor(y / cell) * gw;
    for (let x = 0; x < width; x += 1) {
      const grid = grids.get(labelValues[y * width + x]);
      if (grid) grid[row + Math.floor(x / cell)] += 1;
    }
  }
  const placed = [];
  ids.forEach((id) => {
    const grid = grids.get(id);
    const scored = [];
    for (let gy = 0; gy < gh; gy += 1) {
      for (let gx = 0; gx < gw; gx += 1) {
        let s = 0;
        for (let dy = -1; dy <= 1; dy += 1) for (let dx = -1; dx <= 1; dx += 1) {
          const yy = gy + dy; const xx = gx + dx;
          if (yy >= 0 && yy < gh && xx >= 0 && xx < gw) s += grid[yy * gw + xx] * (dx === 0 && dy === 0 ? 2 : 1);
        }
        if (s > 0) scored.push([s, gx, gy]);
      }
    }
    scored.sort((a, b) => b[0] - a[0]);
    for (const [, gx, gy] of scored.slice(0, 80)) {
      const x = (gx + 0.5) * cell;
      const y = (gy + 0.5) * cell;
      if (placed.every((p) => (p.x - x) ** 2 + (p.y - y) ** 2 >= minGap * minGap)) { placed.push({ id, x, y }); break; }
    }
  });
  return placed;
}

function drawAnnotated() {
  const canvas = $('#annotated');
  if (!canvas || !run.labels) return;
  const { width, height } = run;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(run.photo, 0, 0, width, height);
  const view = $('#ann-view .on')?.dataset.view || 'notes';
  if (view === 'photo') return;
  const alpha = view === 'mask' ? 255 : Math.round(Number($('#ann-opacity').value) * 2.55);
  const showOutlines = view !== 'mask' && $('#ann-outlines').checked && !run.editing;
  const overlay = new ImageData(width, height);
  const lut = paletteLUT(alpha);
  const dim = paletteLUT(Math.round(alpha * 0.25));
  const L = run.labels;
  for (let i = 0; i < L.length; i += 1) {
    const id = L[i];
    const x = i % width;
    const edge = showOutlines && ((x < width - 1 && L[i + 1] !== id) || (i + width < L.length && L[i + width] !== id));
    if (edge) { overlay.data[i * 4] = 20; overlay.data[i * 4 + 1] = 36; overlay.data[i * 4 + 2] = 28; overlay.data[i * 4 + 3] = 210; continue; }
    const table = run.focus && run.focus !== id ? dim : lut;
    overlay.data.set(table.subarray(id * 4, id * 4 + 4), i * 4);
  }
  const layer = Object.assign(document.createElement('canvas'), { width, height });
  layer.getContext('2d').putImageData(overlay, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(layer, 0, 0);
  if (run.editing || view === 'mask') return;
  const r = Math.max(11, Math.round(width / 70));
  ctx.font = `600 ${Math.round(r * 1.05)}px "IBM Plex Mono", ui-monospace, monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  run.anchors.forEach((a, i) => {
    const focused = run.focus === a.id;
    ctx.beginPath();
    ctx.arc(a.x, a.y, focused ? r * 1.25 : r, 0, Math.PI * 2);
    ctx.fillStyle = focused ? '#f0ce48' : '#f4dc78';
    ctx.fill();
    ctx.lineWidth = Math.max(2, r / 5);
    ctx.strokeStyle = '#14241c';
    ctx.stroke();
    ctx.fillStyle = '#14241c';
    ctx.fillText(String(i + 1), a.x, a.y + 1);
  });
}

function renderAnnotation(result) {
  const cats = result.categories;
  const marked = cats.filter((c) => c.area_fraction >= 0.004 || (ALWAYS_MARK.has(c.id) && c.area_fraction >= 0.0005)).slice(0, 10);
  run.anchors = findAnchors(run.labels, run.width, run.height, marked.map((c) => c.id), Math.max(28, run.width / 22));
  const order = new Map(run.anchors.map((a, i) => [a.id, i + 1]));
  const groupName = Object.fromEntries(CORAL_GUIDE.groups.map((g) => [g.key, g.name]));
  const conf = result.mean_confidence;
  const contributed = Boolean(result.contribution);
  const algae = cats.find((c) => c.id === 10);
  $('#annotate-body').innerHTML = `
    <div class="annotate">
      <div class="annotate-main">
        <div class="viewer"><canvas id="annotated"></canvas></div>
        <div class="controls">
          <div class="seg" id="ann-view"><button data-view="notes" class="on">Field notes</button><button data-view="mask">Mask</button><button data-view="photo">Photo</button></div>
          <label class="slider">Fill <input id="ann-opacity" type="range" min="0" max="100" value="42"></label>
          <label class="check small"><input id="ann-outlines" type="checkbox" checked> Outlines</label>
          <button id="ann-download" class="ghost small" type="button">Download image</button>
        </div>
        <div class="kpis">
          <div><span class="kpi">${pct(result.coral_cover_fraction)}</span><span class="muted tiny">predicted coral cover (share of image pixels)</span></div>
          <div><span class="kpi">${conf >= 0.8 ? 'High' : conf >= 0.6 ? 'Medium' : 'Low'}</span><span class="muted tiny">mean confidence (relative, uncalibrated)</span></div>
          <div><span class="kpi">${cats.length}</span><span class="muted tiny">categories found</span></div>
        </div>
        ${result.warnings.map((w) => `<p class="warn">${esc(w)}</p>`).join('')}
        ${algae ? `<p class="note"><b>Algae:</b> ${algae.area_fraction < 0.001 ? 'less than 0.1%' : pct(algae.area_fraction)} of the photo is algae-covered substrate. Coralscapes has a single algae category, so the model shows <em>where</em> algae grow but cannot tell turf, macroalgae or species apart.</p>` : ''}
        <div id="editor" class="server-only" ${contributed ? '' : 'hidden'}>
          <div class="row-between"><button id="edit-toggle" class="ghost small" type="button">Correct the mask</button><span id="edit-status" class="muted tiny" role="status"></span></div>
          <div id="edit-tools" class="edit-tools" hidden>
            <label class="small">Paint <select id="paint-label"></select></label>
            <label class="slider">Brush <input id="brush" type="range" min="2" max="80" value="14"></label>
            <button id="undo" class="ghost small" type="button">Undo</button>
            <button id="reset-mask" class="ghost small" type="button">Reset</button>
            <button id="save-mask" class="btn small" type="button">Save correction</button>
            <p class="muted tiny">Drag on the image to paint the selected category. “Unlabelled” marks areas you are unsure of; training ignores them.</p>
          </div>
        </div>
      </div>
      <ol class="legend">
        ${cats.map((c) => `
          <li data-id="${c.id}" class="${order.has(c.id) ? '' : 'unmarked'}">
            <span class="marker">${order.get(c.id) || '·'}</span>
            <div class="legtext">
              <span class="legname"><span class="swatch" style="background:${rgb(c.color)}"></span>${esc(c.name)}
                <span class="muted tiny">${esc(groupName[CORAL_GUIDE.groupOf(c.id)] || '')}</span></span>
              <span class="muted small">${esc(CORAL_GUIDE.describe(c.id))}</span>
              <span class="mono tiny muted">${c.area_fraction < 0.001 ? '&lt;0.1%' : pct(c.area_fraction)} of photo · confidence ${c.mean_confidence.toFixed(2)}</span>
            </div>
            ${contributed ? `<label class="wrongbox tiny" title="Mark this category as wrong"><input type="checkbox" class="wrong" value="${c.id}"> wrong</label>` : ''}
          </li>`).join('')}
      </ol>
    </div>`;
  $('#annotate-body').hidden = false;
  drawAnnotated();
  $$('#ann-view button').forEach((b) => b.addEventListener('click', () => {
    $$('#ann-view button').forEach((x) => x.classList.toggle('on', x === b));
    drawAnnotated();
  }));
  $('#ann-opacity').addEventListener('input', drawAnnotated);
  $('#ann-outlines').addEventListener('change', drawAnnotated);
  $('#ann-download').addEventListener('click', () => {
    const link = Object.assign(document.createElement('a'), { download: `coralspotter-${(result.filename || 'photo').replace(/\.[^.]+$/, '')}.png`, href: $('#annotated').toDataURL('image/png') });
    link.click();
  });
  $$('.legend li').forEach((li) => {
    li.addEventListener('mouseenter', () => { run.focus = Number(li.dataset.id); drawAnnotated(); });
    li.addEventListener('mouseleave', () => { run.focus = null; drawAnnotated(); });
  });
  if (contributed) setupEditor(result);
}

// ---------- cloud contribution upload ----------
function canvasBlob(canvas, type, quality) { return new Promise((resolve) => canvas.toBlob(resolve, type, quality)); }
function greyCanvas(values, width, height, scale = 1) {
  const canvas = Object.assign(document.createElement('canvas'), { width, height });
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(width, height);
  for (let i = 0; i < values.length; i += 1) {
    const v = Math.round(values[i] * scale);
    image.data[i * 4] = v; image.data[i * 4 + 1] = v; image.data[i * 4 + 2] = v; image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}
// Photo downscaled to <= 2048 px and re-encoded (drops EXIF/GPS); total kept under the 4 MB API limit.
async function uploadContribution(original, result, file) {
  const scale = Math.min(1, 2048 / Math.max(original.width, original.height));
  const photo = Object.assign(document.createElement('canvas'), { width: Math.round(original.width * scale), height: Math.round(original.height * scale) });
  const pctx = photo.getContext('2d');
  pctx.imageSmoothingQuality = 'high';
  pctx.drawImage(original, 0, 0, photo.width, photo.height);
  const labelsPng = await canvasBlob(greyCanvas(run.labels, run.width, run.height), 'image/png');
  const confidencePng = await canvasBlob(greyCanvas(run.confidence, run.width, run.height, 255), 'image/png');
  let jpeg = null;
  for (const quality of [0.92, 0.85, 0.75, 0.6]) {
    jpeg = await canvasBlob(photo, 'image/jpeg', quality);
    if (jpeg.size + labelsPng.size + confidencePng.size < 3.8 * 1024 * 1024) break;
  }
  const { images, ...summary } = result;
  const form = new FormData();
  form.append('photo', jpeg, (file.name || 'photo').replace(/\.[^.]+$/, '') + '.jpg');
  form.append('labels', labelsPng, 'labels.png');
  form.append('confidence', confidencePng, 'confidence.png');
  form.append('summary', JSON.stringify(summary));
  return contribApi('/contributions', { method: 'POST', body: form });
}

// ---------- the pipeline ----------
async function analyze(file) {
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) { showError('File is larger than 25 MB.'); return; }
  const token = ++run.token;
  const alive = () => token === run.token;
  $('#analyze-error').hidden = true;
  $('#feedback-card').hidden = true;
  buildTimeline();
  let info;
  try { info = await modelReady; } catch (error) { showError(`The model could not be loaded: ${error.message}`); return; }
  const maxSize = info.inference_max_size || [1024, 512];
  const mean = info.mean || CoralSteps.MEAN;
  const std = info.std || CoralSteps.STD;
  let current = 'decode';
  try {
    setStage('decode', 'run', { status: 'running…' });
    let t = performance.now();
    const bitmap = await CoralSteps.decode(file);
    CoralSteps.validate(bitmap);
    const original = Object.assign(document.createElement('canvas'), { width: bitmap.width, height: bitmap.height });
    original.getContext('2d').drawImage(bitmap, 0, 0);
    setStage('decode', 'done', { status: `done · ${ms((performance.now() - t) / 1000)}`, visual: figure(original, file.name),
      tech: `${file.type || 'image'} · ${(file.size / 1e6).toFixed(2)} MB · ${bitmap.width}×${bitmap.height} px · orientation applied · RGB uint8` });
    await nextPaint(); await pause(); if (!alive()) return;

    current = 'resize';
    setStage('resize', 'run', { status: 'running…' });
    t = performance.now();
    const prep = CoralSteps.resize(bitmap, maxSize);
    setStage('resize', 'done', { status: `done · ${ms((performance.now() - t) / 1000)}`, visual: figure(copyCanvas(prep.canvas), `${prep.width}×${prep.height} model input`),
      tech: `scale ${prep.scale.toFixed(3)} · ${bitmap.width}×${bitmap.height} → ${prep.width}×${prep.height} · fits ${maxSize[0]}×${maxSize[1]} · bilinear` });
    await nextPaint(); await pause(); if (!alive()) return;

    current = 'normalise';
    setStage('normalise', 'run', { status: 'running…' });
    t = performance.now();
    const norm = CoralSteps.normalize(prep.canvas, mean, std);
    const chans = ['red', 'green', 'blue'].map((name, c) => figure(CoralSteps.channelCanvas(norm, c), `${name} · mean ${norm.channels[c].mean.toFixed(2)}`));
    const strip = document.createElement('div'); strip.className = 'channels'; strip.append(...chans);
    setStage('normalise', 'done', { status: `done · ${ms((performance.now() - t) / 1000)}`, visual: strip,
      tech: `(x/255 − μ)/σ · μ=[${mean.map((m) => m.toFixed(3)).join(' ')}] σ=[${std.map((s) => s.toFixed(3)).join(' ')}] · tensor 1×3×${norm.height}×${norm.width} float32 · range ${Math.min(...norm.channels.map((c) => c.min)).toFixed(2)}…${Math.max(...norm.channels.map((c) => c.max)).toFixed(2)}` });
    await nextPaint(); await pause(); if (!alive()) return;

    current = 'model';
    const views = [figure(copyCanvas(prep.canvas), 'input')];
    if (info.tta) {
      const mirrored = Object.assign(document.createElement('canvas'), { width: prep.width, height: prep.height });
      const mctx = mirrored.getContext('2d'); mctx.translate(prep.width, 0); mctx.scale(-1, 1); mctx.drawImage(prep.canvas, 0, 0);
      views.push(figure(mirrored, 'mirrored input'));
    }
    const pair = document.createElement('div'); pair.className = 'channels two'; pair.append(...views);
    setStage('model', 'run', { status: 'running… 0.0 s', visual: pair,
      tech: `${info.architecture || 'deeplabv3_mobilenet_v3_large'} · ${info.tta ? '2 passes (original + mirror), averaged' : '1 pass'} · logits 1×39×${norm.height}×${norm.width}` });
    t = performance.now();
    const timer = setInterval(() => { if (alive()) $('.status', stageCard('model')).textContent = `running… ${((performance.now() - t) / 1000).toFixed(1)} s`; }, 100);
    let result;
    try {
      if (BROWSER) {
        const out = await CoralBrowser.run(norm);
        const seconds = (performance.now() - t) / 1000;
        result = CoralBrowser.summarize(out.labels, out.confidence, prep.width, prep.height, { width: bitmap.width, height: bitmap.height }, seconds, info);
        result.filename = file.name;
        Object.assign(run, { labels: Uint8Array.from(out.labels), confidence: Float32Array.from(out.confidence), width: prep.width, height: prep.height });
      } else {
        const form = new FormData();
        form.append('file', file);
        const contribute = $('#contribute').checked;
        result = await api(`/predict?images=true&contribute=${contribute}`, { method: 'POST', body: form });
        const [lab, conf] = await Promise.all([decodeChannel(result.images.labels), decodeChannel(result.images.confidence)]);
        Object.assign(run, { labels: lab.values, confidence: Float32Array.from(conf.values, (v) => v / 255), width: lab.width, height: lab.height });
      }
    } finally { clearInterval(timer); }
    if (!alive()) return;
    const total = (performance.now() - t) / 1000;
    setStage('model', 'done', { status: `done · ${ms(total)}`,
      tech: `${info.architecture || 'deeplabv3_mobilenet_v3_large'} · ${info.tta ? '2 passes (original + mirror), averaged' : '1 pass'} · ${result.runtime} on ${result.device}` +
        (BROWSER ? '' : ` · server ${ms(result.elapsed_seconds)} of ${ms(total)} round trip`) });
    run.result = result;
    run.photo = prep.canvas;
    run.original = run.labels.slice();
    await nextPaint(); await pause(); if (!alive()) return;

    current = 'probabilities';
    setStage('probabilities', 'run', { status: 'running…' });
    t = performance.now();
    const heat = confidenceCanvas(run.confidence, run.width, run.height);
    setStage('probabilities', 'done', { status: `done · ${ms((performance.now() - t) / 1000)}`, visual: figure(heat, 'dark = unsure · yellow = sure'),
      tech: `softmax over 39 classes · max probability per pixel · mean ${result.mean_confidence.toFixed(2)} · ${pct(result.low_confidence_fraction, 0)} of pixels below ${result.low_confidence_threshold}` });
    await nextPaint(); await pause(); if (!alive()) return;

    current = 'labels';
    setStage('labels', 'run', { status: 'running…' });
    t = performance.now();
    const mask = maskCanvas(run.labels, run.width, run.height);
    setStage('labels', 'done', { status: `done · ${ms((performance.now() - t) / 1000)}`, visual: figure(mask, 'official Coralscapes colours'),
      tech: `argmax → raw IDs 1–39 · ${result.categories.length} categories present · ${run.width}×${run.height} label map` });
    await nextPaint(); await pause(); if (!alive()) return;

    current = 'annotate';
    setStage('annotate', 'run', { status: 'running…' });
    if (CLOUD && contributionsEnabled() && $('#contribute').checked) {
      setStage('annotate', 'run', { status: 'saving to dataset…' });
      try {
        result.contribution = await uploadContribution(original, result, file);
      } catch (error) {
        result.contribution = null;
        result.warnings = [...result.warnings, `Not added to the dataset: ${error.message}`];
      }
      if (!alive()) return;
    }
    t = performance.now();
    renderAnnotation(result);
    setStage('annotate', 'done', { status: `done · ${ms((performance.now() - t) / 1000)}` });
    renderFeedback(result);
    if (contributionsEnabled()) refreshCount();
  } catch (error) {
    if (!alive()) return;
    setStage(current, 'error', { status: 'failed' });
    showError(error.message || 'Analysis failed');
  }
}
function showError(message) {
  const box = $('#analyze-error');
  box.textContent = message;
  box.hidden = false;
}

// ---------- feedback ----------
function renderFeedback(result) {
  const card = $('#feedback-card');
  if (!result.contribution) { card.hidden = true; return; }
  card.hidden = false;
  run.rating = null;
  $$('#rating button').forEach((b) => b.classList.remove('on'));
  $('#feedback-status').textContent = result.contribution.created ? 'Added to the dataset.' : 'This photo was already in the dataset; feedback updates it.';
}
$$('#rating button').forEach((button) => button.addEventListener('click', () => {
  run.rating = button.dataset.rating;
  $$('#rating button').forEach((b) => b.classList.toggle('on', b === button));
}));
$('#send-feedback').addEventListener('click', async () => {
  const id = run.result?.contribution?.id;
  if (!id) return;
  const depth = $('#depth').value;
  const body = { rating: run.rating, wrong_category_ids: $$('.legend .wrong:checked').map((b) => Number(b.value)),
    notes: $('#notes').value || null, site: $('#site').value || null,
    depth_m: depth === '' ? null : Number(depth), captured_on: $('#captured').value || null };
  try {
    await contribApi(`/contributions/${id}/feedback`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    $('#feedback-status').textContent = 'Feedback saved — thank you.';
  } catch (error) { $('#feedback-status').textContent = `Could not save feedback: ${error.message}`; }
});

// ---------- mask correction (server mode, contributed photos) ----------
async function setupEditor(result) {
  const id = result.contribution.id;
  try {
    if (CLOUD) throw new Error('fresh contribution');   // cloud items are edited right after analysis
    const saved = await decodeChannel(`/contributions/${id}/corrected_label.png`);
    if (saved.width === run.width && saved.height === run.height) {
      run.labels = saved.values; run.original = saved.values.slice();
      $('#edit-status').textContent = 'Showing your saved correction.';
      drawAnnotated();
    }
  } catch (_) { /* no correction saved yet */ }
  $('#paint-label').innerHTML = '<option value="0">Unlabelled (unsure)</option>' +
    [...labels].sort((a, b) => a.name.localeCompare(b.name)).map((l) => `<option value="${l.id}">${esc(l.name)}${l.is_coral ? ' (coral)' : ''}</option>`).join('');
  $('#edit-toggle').addEventListener('click', () => {
    run.editing = !run.editing;
    $('#edit-tools').hidden = !run.editing;
    $('.viewer').classList.toggle('editing', run.editing);
    $('#edit-toggle').textContent = run.editing ? 'Stop editing' : 'Correct the mask';
    drawAnnotated();
  });
  const canvas = $('#annotated');
  canvas.addEventListener('pointerdown', (event) => {
    if (!run.editing) return;
    run.undo.push(run.labels.slice());
    if (run.undo.length > 25) run.undo.shift();
    run.painting = true;
    try { canvas.setPointerCapture(event.pointerId); } catch (_) { /* synthetic or released pointer */ }
    paintAt(event);
  });
  canvas.addEventListener('pointermove', (event) => { if (run.painting) paintAt(event); });
  ['pointerup', 'pointercancel'].forEach((type) => canvas.addEventListener(type, () => { run.painting = false; }));
  $('#undo').addEventListener('click', () => { if (run.undo.length) { run.labels = run.undo.pop(); drawAnnotated(); } });
  $('#reset-mask').addEventListener('click', () => { run.undo.push(run.labels.slice()); run.labels = run.original.slice(); drawAnnotated(); });
  $('#save-mask').addEventListener('click', async () => {
    const out = Object.assign(document.createElement('canvas'), { width: run.width, height: run.height });
    const ctx = out.getContext('2d');
    const image = ctx.createImageData(run.width, run.height);
    for (let i = 0; i < run.labels.length; i += 1) image.data.set([run.labels[i], run.labels[i], run.labels[i], 255], i * 4);
    ctx.putImageData(image, 0, 0);
    const blob = await new Promise((resolve) => out.toBlob(resolve, 'image/png'));
    try {
      await contribApi(`/contributions/${id}/label`, { method: 'POST', headers: { 'Content-Type': 'image/png' }, body: blob });
      run.original = run.labels.slice();
      $('#edit-status').textContent = 'Correction saved — this photo now counts as human-corrected.';
    } catch (error) { $('#edit-status').textContent = `Could not save: ${error.message}`; }
  });
}
function paintAt(event) {
  const canvas = $('#annotated');
  const rect = canvas.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * run.width;
  const y = ((event.clientY - rect.top) / rect.height) * run.height;
  const radius = Number($('#brush').value) * (run.width / 1024);
  const value = Number($('#paint-label').value);
  for (let py = Math.max(0, Math.floor(y - radius)); py <= Math.min(run.height - 1, Math.ceil(y + radius)); py += 1) {
    for (let px = Math.max(0, Math.floor(x - radius)); px <= Math.min(run.width - 1, Math.ceil(x + radius)); px += 1) {
      if ((px - x) ** 2 + (py - y) ** 2 <= radius * radius) run.labels[py * run.width + px] = value;
    }
  }
  if (!run.frame) run.frame = requestAnimationFrame(() => { run.frame = 0; drawAnnotated(); });
}

// ---------- upload ----------
const drop = $('#drop');
$('#file').addEventListener('change', (event) => analyze(event.target.files[0]));
['dragenter', 'dragover'].forEach((type) => drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((type) => drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (event) => analyze(event.dataTransfer.files[0]));
