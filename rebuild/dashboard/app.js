'use strict';
// CoralSpotter dashboard. mode 'api' talks to serve.py on the same origin (contributions, editing);
// mode 'browser' (static/Vercel build) runs the ONNX model in the page via browser-inference.js.
const CONFIG = Object.assign({ mode: 'api', dataBase: '/dashboard-data/', productionUrl: '/production', modelBase: 'model/' },
  window.CORALSPOTTER_CONFIG || {});
const BROWSER = CONFIG.mode === 'browser';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (value, digits = 1) => (value === null || value === undefined ? '—' : `${(value * 100).toFixed(digits)}%`);
const rgb = (color) => `rgb(${color.join(',')})`;

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (_) { /* not JSON */ }
    const error = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    error.status = response.status;
    throw error;
  }
  return response.json();
}

// ---------- tabs ----------
const TABS = ['analyze', 'models', 'dataset'];
const loaded = {};
function showTab(name) {
  $$('.tabs button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
  $$('.tab').forEach((t) => { t.hidden = t.id !== `tab-${name}`; });
  if (name === 'models' && !loaded.models) { loaded.models = true; loadModels(); }
  if (name === 'dataset') loadDataset(true);
  try { localStorage.setItem('coralspotter-tab', name); } catch (_) { /* storage unavailable */ }
  if (location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);
}
window.addEventListener('hashchange', () => { const tab = location.hash.slice(1); if (TABS.includes(tab)) showTab(tab); });
$$('.tabs button').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));

// ---------- model badge ----------
let labels = [];
async function loadModelInfo() {
  try {
    const info = BROWSER ? (await CoralBrowser.load(CONFIG.modelBase), CoralBrowser.modelInfo()) : await api('/model');
    labels = info.labels;
    const badge = $('#model-badge');
    badge.textContent = `${info.model_version} · ${info.runtime || 'pytorch'}${info.tta ? ' + TTA' : ''}${info.release_approved ? ' · approved' : ' · experimental'}`;
    badge.className = `badge ${info.release_approved ? 'ok' : 'exp'}`;
    badge.title = `Validation mean IoU ${pct(info.validation?.mean_iou)}; checkpoint ${String(info.checkpoint_sha256 || '').slice(0, 12)}`;
  } catch (error) {
    $('#model-badge').textContent = 'model unavailable';
  }
}

// ---------- analyze ----------
const state = { photo: null, mask: null, confidence: null, view: 'overlay', result: null, rating: null };

function setStatus(message, isError = false) {
  const box = $('#status');
  box.hidden = !message;
  box.textContent = message || '';
  box.classList.toggle('error', isError);
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('Could not display image'));
    image.src = src;
  });
}

function draw() {
  const canvas = $('#canvas');
  const { photo, mask, confidence } = state;
  if (!mask) return;
  canvas.width = mask.naturalWidth || mask.width;   // <img> or the editor <canvas>
  canvas.height = mask.naturalHeight || mask.height;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.globalAlpha = 1;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (state.view !== 'mask' && state.view !== 'confidence') ctx.drawImage(photo, 0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = false;
  if (state.view === 'overlay') {
    ctx.globalAlpha = Number($('#opacity').value) / 100;
    ctx.drawImage(mask, 0, 0);
  } else if (state.view === 'mask') {
    ctx.drawImage(mask, 0, 0);
  } else if (state.view === 'confidence') {
    ctx.drawImage(confidence, 0, 0);
  }
  ctx.globalAlpha = 1;
}

$$('#view-mode button').forEach((button) => button.addEventListener('click', () => {
  state.view = button.dataset.view;
  $$('#view-mode button').forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
  $('#opacity').disabled = state.view !== 'overlay';
  draw();
}));
$('#opacity').addEventListener('input', draw);

function renderResult(result) {
  $('#result-card').hidden = false;
  $('#detail').hidden = false;
  $('#coral-cover').textContent = pct(result.coral_cover_fraction);
  const conf = result.mean_confidence;
  $('#confidence').textContent = conf >= 0.8 ? 'High' : conf >= 0.6 ? 'Medium' : 'Low';
  $('#confidence').title = `max-softmax mean ${conf.toFixed(3)} (uncalibrated)`;
  $('#warnings').innerHTML = result.warnings.map((w) => `<div class="warn">${esc(w)}</div>`).join('');
  $('#timing').textContent = `${result.input.width}×${result.input.height} photo · mask ${result.output.width}×${result.output.height} · ` +
    `${result.elapsed_seconds.toFixed(2)} s on ${result.device} (${result.runtime})`;
  $('#categories').innerHTML = result.categories.map((c) => `
    <li>
      <input type="checkbox" class="wrong" value="${c.id}" aria-label="${esc(c.name)} looks wrong">
      <span class="swatch" style="background:${rgb(c.color)}"></span>
      <span class="cat-name">${esc(c.name)}${c.is_coral ? ' <small>coral</small>' : ''}
        <div class="meter" title="mean confidence ${c.mean_confidence.toFixed(2)}"><i style="width:${(c.mean_confidence * 100).toFixed(0)}%"></i></div></span>
      <span class="num">${c.area_fraction < 0.001 ? '&lt;0.1%' : pct(c.area_fraction)}</span>
    </li>`).join('');
  const contributed = Boolean(result.contribution);
  $('#no-contribution').hidden = contributed;
  $('#send-feedback').disabled = !contributed;
  $('#feedback-status').textContent = contributed
    ? (result.contribution.created ? 'Added to the dataset.' : 'This photo was already in the dataset; feedback updates it.')
    : '';
  state.rating = null;
  $$('#rating button').forEach((b) => b.setAttribute('aria-pressed', 'false'));
}

async function analyze(file) {
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) { setStatus('File is larger than 25 MB.', true); return; }
  setStatus(BROWSER ? `Analyzing ${file.name} in your browser…` : `Analyzing ${file.name}…`);
  const form = new FormData();
  form.append('file', file);
  const contribute = !BROWSER && $('#contribute').checked;
  try {
    const result = BROWSER ? await CoralBrowser.predict(file)
      : await api(`/predict?images=true&contribute=${contribute}`, { method: 'POST', body: form });
    const photoUrl = URL.createObjectURL(file);
    [state.photo, state.mask, state.confidence] = await Promise.all([
      loadImage(photoUrl), loadImage(result.images.mask), loadImage(result.images.confidence)]);
    state.result = result;
    renderResult(result);
    draw();
    setupEditor(result);
    setStatus('');
    refreshCount();
  } catch (error) {
    setStatus(error.message || 'Analysis failed', true);
  }
}

const drop = $('#drop');
$('#file').addEventListener('change', (event) => analyze(event.target.files[0]));
['dragenter', 'dragover'].forEach((type) => drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((type) => drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (event) => analyze(event.dataTransfer.files[0]));

$$('#rating button').forEach((button) => button.addEventListener('click', () => {
  state.rating = button.dataset.rating;
  $$('#rating button').forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
}));

$('#send-feedback').addEventListener('click', async () => {
  const id = state.result?.contribution?.id;
  if (!id) return;
  const depth = $('#depth').value;
  const body = {
    rating: state.rating,
    wrong_category_ids: $$('#categories .wrong:checked').map((box) => Number(box.value)),
    notes: $('#notes').value || null, site: $('#site').value || null,
    depth_m: depth === '' ? null : Number(depth), captured_on: $('#captured').value || null,
  };
  try {
    await api(`/contributions/${id}/feedback`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    $('#feedback-status').textContent = 'Feedback saved — thank you.';
  } catch (error) {
    $('#feedback-status').textContent = `Could not save feedback: ${error.message}`;
  }
});

// ---------- mask correction ----------
const editor = { labels: null, original: null, width: 0, height: 0, canvas: null, undo: [], painting: false, dirty: false, frame: 0 };

function labelColor(id) {
  const label = labels.find((l) => l.id === id);
  return label ? label.color : [0, 0, 0];
}

async function decodeLabels(url) {
  const image = await loadImage(url);
  const canvas = Object.assign(document.createElement('canvas'), { width: image.naturalWidth, height: image.naturalHeight });
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(image, 0, 0);
  const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const out = new Uint8Array(canvas.width * canvas.height);
  for (let i = 0; i < out.length; i += 1) out[i] = rgba[i * 4];
  if (out.some((v) => v > 39)) throw new Error('Unexpected label values');
  return { values: out, width: canvas.width, height: canvas.height };
}

function renderEditorMask() {
  const ctx = editor.canvas.getContext('2d');
  const image = ctx.createImageData(editor.width, editor.height);
  const lut = new Uint8ClampedArray(40 * 4);
  for (let id = 1; id < 40; id += 1) lut.set([...labelColor(id), 255], id * 4);   // id 0 stays transparent
  for (let i = 0; i < editor.labels.length; i += 1) image.data.set(lut.subarray(editor.labels[i] * 4, editor.labels[i] * 4 + 4), i * 4);
  ctx.putImageData(image, 0, 0);
  state.mask = editor.canvas;
  draw();
}

async function setupEditor(result) {
  const box = $('#editor');
  box.hidden = !result.contribution;
  $('#edit-tools').hidden = true;
  $('.viewer').classList.remove('editing');
  $('#edit-toggle').textContent = 'Edit mask';
  $('#edit-status').textContent = '';
  editor.labels = null;
  if (!result.contribution) return;
  const id = result.contribution.id;
  let decoded;
  try { decoded = await decodeLabels(`/contributions/${id}/corrected_label.png`); $('#edit-status').textContent = 'Showing your saved correction.'; } catch (_) {
    try { decoded = await decodeLabels(`/contributions/${id}/pseudo_label.png`); } catch (error) { box.hidden = true; return; }
  }
  Object.assign(editor, { labels: decoded.values, original: decoded.values.slice(), width: decoded.width, height: decoded.height, undo: [], dirty: false });
  editor.canvas = Object.assign(document.createElement('canvas'), { width: decoded.width, height: decoded.height });
  $('#paint-label').innerHTML = '<option value="0">Unlabelled (unsure)</option>' +
    [...labels].sort((a, b) => a.name.localeCompare(b.name)).map((l) => `<option value="${l.id}">${esc(l.name)}${l.is_coral ? ' (coral)' : ''}</option>`).join('');
  renderEditorMask();
}

function paintAt(event) {
  const canvas = $('#canvas');
  const rect = canvas.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * editor.width;
  const y = ((event.clientY - rect.top) / rect.height) * editor.height;
  const radius = Number($('#brush').value) * (editor.width / 1024);
  const value = Number($('#paint-label').value);
  const r2 = radius * radius;
  for (let py = Math.max(0, Math.floor(y - radius)); py <= Math.min(editor.height - 1, Math.ceil(y + radius)); py += 1) {
    for (let px = Math.max(0, Math.floor(x - radius)); px <= Math.min(editor.width - 1, Math.ceil(x + radius)); px += 1) {
      if ((px - x) ** 2 + (py - y) ** 2 <= r2) editor.labels[py * editor.width + px] = value;
    }
  }
  editor.dirty = true;
  if (!editor.frame) editor.frame = requestAnimationFrame(() => { editor.frame = 0; renderEditorMask(); });
}

$('#edit-toggle').addEventListener('click', () => {
  const tools = $('#edit-tools');
  tools.hidden = !tools.hidden;
  $('.viewer').classList.toggle('editing', !tools.hidden);
  $('#edit-toggle').textContent = tools.hidden ? 'Edit mask' : 'Stop editing';
  if (!tools.hidden && state.view === 'photo') $$('#view-mode button')[0].click();
});
$('#canvas').addEventListener('pointerdown', (event) => {
  if ($('#edit-tools').hidden || !editor.labels) return;
  editor.undo.push(editor.labels.slice());
  if (editor.undo.length > 25) editor.undo.shift();
  editor.painting = true;
  try { $('#canvas').setPointerCapture(event.pointerId); } catch (_) { /* synthetic or already-released pointer */ }
  paintAt(event);
});
$('#canvas').addEventListener('pointermove', (event) => { if (editor.painting) paintAt(event); });
['pointerup', 'pointercancel'].forEach((type) => $('#canvas').addEventListener(type, () => { editor.painting = false; }));
$('#undo').addEventListener('click', () => { if (editor.undo.length) { editor.labels = editor.undo.pop(); renderEditorMask(); } });
$('#reset-mask').addEventListener('click', () => { editor.undo.push(editor.labels.slice()); editor.labels = editor.original.slice(); renderEditorMask(); });
$('#save-mask').addEventListener('click', async () => {
  const id = state.result?.contribution?.id;
  if (!id || !editor.labels) return;
  const canvas = Object.assign(document.createElement('canvas'), { width: editor.width, height: editor.height });
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(editor.width, editor.height);
  for (let i = 0; i < editor.labels.length; i += 1) image.data.set([editor.labels[i], editor.labels[i], editor.labels[i], 255], i * 4);
  ctx.putImageData(image, 0, 0);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
  try {
    await api(`/contributions/${id}/label`, { method: 'POST', headers: { 'Content-Type': 'image/png' }, body: blob });
    editor.original = editor.labels.slice();
    editor.dirty = false;
    $('#edit-status').textContent = 'Correction saved — this photo now counts as human-corrected.';
  } catch (error) {
    $('#edit-status').textContent = `Could not save: ${error.message}`;
  }
});

// ---------- models ----------
let curveChart = null;
async function loadModels() {
  const [runs, manifest, production] = await Promise.all([
    api(`${CONFIG.dataBase}runs.json`).catch(() => ({ runs: [] })),
    api(`${CONFIG.dataBase}manifest.json`).catch(() => null),
    api(CONFIG.productionUrl).catch(() => null),
  ]);
  const productionRun = production?.run_id || runs.candidate_run;
  renderProduction(production);
  $('#runs-table').innerHTML = `
    <thead><tr><th>Run</th><th>Shuffle</th><th>LR</th><th>Class weights</th><th class="num">Epochs</th><th class="num">Best epoch</th>
      <th class="num">Mean IoU</th><th class="num">Coral precision</th><th class="num">Coral recall</th><th class="num">Pixel acc.</th><th class="num">Classes &gt; 0</th></tr></thead>
    <tbody>${runs.runs.map((r) => `
      <tr class="${r.run_id === productionRun ? 'prod' : ''}">
        <td>${esc(r.run_id)}${r.run_id === productionRun ? ' ★' : ''}</td><td>${esc(r.shuffle)}</td><td>${esc(r.config.lr_schedule)}</td>
        <td>${esc(r.config.class_weights)}</td><td class="num">${r.epochs}</td><td class="num">${r.best_epoch}</td>
        <td class="num">${pct(r.best.mean_iou)}</td><td class="num">${pct(r.best.coral_precision)}</td><td class="num">${pct(r.best.coral_recall)}</td>
        <td class="num">${pct(r.best.pixel_accuracy)}</td><td class="num">${r.best.positive_iou_classes}/39</td></tr>`).join('')}</tbody>`;
  const details = await Promise.all(runs.runs.map((r) => api(`${CONFIG.dataBase}runs/${r.run_id}.json`).catch(() => null)));
  drawCurves(details.filter(Boolean), productionRun);
  const prodDetail = details.find((d) => d && d.run_id === productionRun);
  const perClass = production?.validation?.per_class_iou;
  const classes = (prodDetail?.best_classes || []).map((c) => ({ ...c, iou: perClass ? perClass[c.id - 1] : c.iou }));
  drawClassBars(classes);
  if (manifest) {
    $('#limitations').innerHTML = manifest.limitations.map((l) => `<li>${esc(l)}</li>`).join('');
    $('#citation').textContent = `Dataset: ${manifest.dataset.citation} · revision ${String(manifest.dataset.revision).slice(0, 10)}`;
  }
}

function renderProduction(p) {
  const box = $('#production');
  if (!p) { box.innerHTML = '<p class="fine">No model has been promoted yet. Run <code>python rebuild/promote.py</code>.</p>'; return; }
  const v = p.validation, t = p.test;
  box.innerHTML = `
    <p><b>${esc(p.run_id)}</b> · epoch ${p.epoch} · ${p.tta ? 'horizontal-flip test-time augmentation' : 'single pass'} · ${esc(p.runtime)} ·
      <span class="tag ${p.release_approved ? 'accepted' : 'rejected'}">${p.release_approved ? 'meets release criteria' : 'does not meet release criteria'}</span></p>
    <div class="prod-grid">
      <div><b>${pct(v.mean_iou)}</b><span>validation mean IoU</span></div>
      <div><b>${pct(t?.mean_iou)}</b><span>test mean IoU (one-time)</span></div>
      <div><b>${pct(v.coral_precision)} / ${pct(v.coral_recall)}</b><span>validation coral precision / recall</span></div>
      <div><b>${pct(t?.coral_precision)} / ${pct(t?.coral_recall)}</b><span>test coral precision / recall</span></div>
      <div><b>${pct(v.pixel_accuracy)}</b><span>validation pixel accuracy</span></div>
    </div>
    <ul class="criteria">${p.criteria.map((c) => `<li class="${c.passed ? '' : 'fail'}">${esc(c.description)} — ${esc(c.observed)}</li>`).join('')}</ul>
    <p class="fine">Promoted ${esc(p.promoted_at)}. ${esc(p.note || '')}</p>`;
}

function drawCurves(details, productionRun) {
  const canvas = $('#curve-chart');
  if (!window.Chart) { canvas.replaceWith(Object.assign(document.createElement('p'), { className: 'fine', textContent: 'Chart library unavailable (offline?).' })); return; }
  const palette = ['#0b7a75', '#e07a1f', '#6b5bd6', '#c2386b', '#3a8fd1', '#8a9a1f', '#7d5a3c'];
  if (curveChart) curveChart.destroy();
  curveChart = new Chart(canvas, {
    type: 'line',
    data: { datasets: details.map((d, i) => ({
      label: d.run_id + (d.run_id === productionRun ? ' ★' : ''),
      data: d.curves.map((c) => ({ x: c.epoch, y: c.mean_iou === null ? null : c.mean_iou * 100 })),
      borderColor: palette[i % palette.length], backgroundColor: palette[i % palette.length],
      borderWidth: d.run_id === productionRun ? 3 : 1.5, pointRadius: 0, tension: 0.2 })) },
    options: { parsing: false, interaction: { mode: 'nearest', intersect: false },
      scales: { x: { type: 'linear', title: { display: true, text: 'epoch' } }, y: { title: { display: true, text: 'mean IoU (%)' }, beginAtZero: true } },
      plugins: { legend: { position: 'bottom', labels: { boxWidth: 10 } } } },
  });
}

function drawClassBars(classes) {
  const sorted = [...classes].sort((a, b) => (b.iou ?? -1) - (a.iou ?? -1));
  $('#class-bars').innerHTML = sorted.map((c) => {
    const color = labels.find((l) => l.id === c.id)?.color || [120, 120, 120];
    // A category with no validation pixels can only score 0 (or n/a); show it as not measured.
    const measured = c.iou !== null && c.iou !== undefined && c.annotated_pixels !== 0;
    return `<div class="bar" title="${esc(c.name)}: IoU ${measured ? pct(c.iou) : 'not measured (no validation pixels)'}">
      <span class="label">${esc(c.name)}</span>
      <span class="track"><span class="fill" style="width:${measured ? (c.iou * 100).toFixed(1) : 0}%;background:${rgb(color)}"></span></span>
      <span class="num">${measured ? pct(c.iou, 0) : c.annotated_pixels === 0 ? 'not in val.' : 'n/a'}</span></div>`;
  }).join('');
}

// ---------- dataset ----------
let growthChart = null;
let offset = 0;
async function refreshCount() {
  if (BROWSER) { $('#dataset-count').hidden = true; return; }
  try { $('#dataset-count').textContent = (await api('/contributions/stats')).total; } catch (_) { $('#dataset-count').textContent = '–'; }
}

async function loadDataset(reset) {
  if (BROWSER) {
    $('#tab-dataset').innerHTML = `<div class="card"><h2>Dataset contributions</h2><p>This public demo runs the model entirely in your browser,
      so photos never leave your device and nothing is stored. Contributing photos, feedback and mask corrections requires the
      CoralSpotter server (<code>python rebuild/serve.py</code>).</p></div>`;
    return;
  }
  let stats;
  try { stats = await api('/contributions/stats'); } catch (error) {
    $('#dataset-kpis').innerHTML = `<div class="card">Contribution store unavailable: ${esc(error.message)}</div>`; return;
  }
  $('#dataset-count').textContent = stats.total;
  const kpi = (value, label) => `<div class="card"><div class="kpi small">${value}</div><div class="kpi-label">${label}</div></div>`;
  $('#dataset-kpis').innerHTML = kpi(stats.total, 'photos contributed') + kpi(stats.by_status.accepted, 'accepted for training export') +
    kpi(stats.by_label_source?.human_corrected ?? 0, 'masks corrected by people') +
    kpi(stats.by_status.unreviewed, 'awaiting review') + kpi(stats.with_feedback, 'with feedback') +
    kpi(pct(stats.mean_coral_cover), 'mean predicted coral cover');
  const max = Math.max(1, ...Object.values(stats.by_rating));
  const ratingNames = { correct: 'Mostly right', partly: 'Partly', wrong: 'Mostly wrong' };
  $('#rating-bars').innerHTML = Object.entries(stats.by_rating).map(([key, count]) => `
    <div class="bar"><span class="label">${ratingNames[key]}</span><span class="track"><span class="fill" style="width:${(100 * count / max).toFixed(0)}%;background:var(--accent)"></span></span><span class="num">${count}</span></div>`).join('');
  if (window.Chart) {
    let running = 0;
    const points = stats.daily.map((d) => ({ x: d.day, y: (running += d.count) }));
    if (growthChart) growthChart.destroy();
    growthChart = new Chart($('#growth-chart'), { type: 'line',
      data: { labels: points.map((p) => p.x), datasets: [{ label: 'total photos', data: points.map((p) => p.y), borderColor: '#0b7a75', backgroundColor: 'rgba(11,122,117,.15)', fill: true, stepped: true, pointRadius: 3 }] },
      options: { scales: { y: { beginAtZero: true, ticks: { precision: 0 } } }, plugins: { legend: { display: false } } } });
  }
  if (reset) { offset = 0; $('#gallery').innerHTML = ''; }
  const status = $('#status-filter').value;
  const { items } = await api(`/contributions?limit=24&offset=${offset}${status ? `&status=${status}` : ''}`);
  offset += items.length;
  $('#more').hidden = items.length < 24;
  $('#gallery').insertAdjacentHTML('beforeend', items.map(tile).join(''));
  if (!offset) $('#gallery').innerHTML = '<p class="fine">No photos yet — analyze one on the Analyze tab.</p>';
}

function tile(item) {
  const ratingNames = { correct: 'rated right', partly: 'rated partly', wrong: 'rated wrong' };
  return `<div class="tile" data-id="${item.id}">
    <a href="/contributions/${item.id}/overlay.jpg" target="_blank" rel="noopener"><img loading="lazy" src="/contributions/${item.id}/thumb.jpg" alt="Contributed reef photo"></a>
    <div class="meta">
      <div><span class="tag ${esc(item.status)}">${esc(item.status)}</span> ${item.rating ? `<span class="tag">${ratingNames[item.rating]}</span>` : ''}
        ${item.label_source === 'human_corrected' ? '<span class="tag accepted">corrected</span>' : ''}</div>
      <div>coral ${pct(item.coral_cover)} · ${esc(item.created_at.replace('T', ' '))}</div>
      ${item.site ? `<div>${esc(item.site)}${item.depth_m !== null ? ` · ${item.depth_m} m` : ''}</div>` : ''}
      <div class="actions"><button data-review="accepted">Accept</button><button data-review="rejected">Reject</button></div>
    </div></div>`;
}

$('#gallery').addEventListener('click', async (event) => {
  const button = event.target.closest('button[data-review]');
  if (!button) return;
  const id = button.closest('.tile').dataset.id;
  try {
    await api(`/contributions/${id}/review`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ status: button.dataset.review }) });
    loadDataset(true);
  } catch (error) { alert(`Review failed: ${error.message}`); }
});
$('#status-filter').addEventListener('change', () => loadDataset(true));
$('#more').addEventListener('click', () => loadDataset(false));

// ---------- start ----------
if (BROWSER) {
  $('#contribute').closest('label').hidden = true;
  $$('#tab-analyze .fine').forEach((p) => { if (p.textContent.includes('Stored on this machine')) p.textContent = 'Runs entirely in your browser: the photo is not uploaded or stored. The first analysis downloads the model (~44 MB) once.'; });
  $('#feedback-card').hidden = true;
}
loadModelInfo();
refreshCount();
let initial = location.hash.slice(1);
if (!TABS.includes(initial)) {
  try { initial = localStorage.getItem('coralspotter-tab') || 'analyze'; } catch (_) { initial = 'analyze'; }
}
showTab(TABS.includes(initial) ? initial : 'analyze');
