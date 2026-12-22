'use strict';
// Shared foundation: configuration, helpers, data loading, routing and the model badge.
// mode 'api' talks to serve.py on the same origin (contributions, feedback, mask editing);
// mode 'browser' (static/Vercel build) runs the ONNX model in the page.

const CONFIG = Object.assign({ mode: 'api', dataBase: '/dashboard-data/', productionUrl: '/production', modelBase: 'model/' },
  window.CORALSPOTTER_CONFIG || {});
const BROWSER = CONFIG.mode === 'browser';
// Cloud: browser inference + hosted contributions (Clerk sign-in, Supabase storage via the /api function).
const CLOUD = BROWSER && Boolean(CONFIG.cloud);

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (value, digits = 1) => (value === null || value === undefined ? '—' : `${(value * 100).toFixed(digits)}%`);
const rgb = (color) => `rgb(${color.join(',')})`;
const ms = (seconds) => (seconds >= 1 ? `${seconds.toFixed(2)} s` : `${Math.max(1, Math.round(seconds * 1000))} ms`);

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

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('Could not display image'));
    image.src = src;
  });
}

// Raw single-channel PNG (label IDs or 0-255 confidence) -> Uint8Array.
async function decodeChannel(url) {
  const image = await loadImage(url);
  const canvas = Object.assign(document.createElement('canvas'), { width: image.naturalWidth, height: image.naturalHeight });
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(image, 0, 0);
  const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const values = new Uint8Array(canvas.width * canvas.height);
  for (let i = 0; i < values.length; i += 1) values[i] = rgba[i * 4];
  return { values, width: canvas.width, height: canvas.height };
}

// Contributions client: the local serve.py API, or the cloud /api with the signed-in user's token.
async function contribApi(path, options = {}) {
  if (!CLOUD) return api(path, options);
  const token = await Auth.token();
  if (!token) { const error = new Error('Sign in to use contributions'); error.status = 401; throw error; }
  return api(`${CONFIG.cloud.apiBase}${path}`, { ...options, headers: { ...(options.headers || {}), Authorization: `Bearer ${token}` } });
}
function contributionFileUrl(item, name) {
  if (CLOUD) return name === 'thumb.jpg' ? item.thumb_url : item.overlay_url;   // short-lived signed URLs
  return `/contributions/${item.id}/${name}`;
}
const contributionsEnabled = () => !BROWSER || (CLOUD && Boolean(window.Auth && Auth.user));
const canReview = () => !BROWSER || (CLOUD && window.Auth && Auth.role === 'reviewer');

// Cached site data; every loader tolerates a missing file.
const data = {};
function loadData(key, url, fallback) {
  if (!data[key]) data[key] = api(url).catch(() => fallback);
  return data[key];
}
const getRuns = () => loadData('runs', `${CONFIG.dataBase}runs.json`, { runs: [] });
const getManifest = () => loadData('manifest', `${CONFIG.dataBase}manifest.json`, null);
const getProduction = () => loadData('production', CONFIG.productionUrl, null);

// ---------- model info and badge ----------
let labels = [];
let modelInfo = null;
const modelReady = (async () => {
  try {
    modelInfo = BROWSER ? (await CoralBrowser.load(CONFIG.modelBase), CoralBrowser.modelInfo()) : await api('/model');
    labels = modelInfo.labels;
    const badge = $('#model-badge');
    badge.textContent = `model ${String(modelInfo.model_version).slice(0, 8)}${modelInfo.tta ? ' · TTA' : ''} · ${modelInfo.release_approved ? 'approved' : 'experimental'}`;
    badge.classList.toggle('ok', Boolean(modelInfo.release_approved));
    badge.title = `${modelInfo.model_version} · ${modelInfo.runtime} · validation mean IoU ${pct(modelInfo.validation?.mean_iou)}`;
  } catch (error) {
    $('#model-badge').textContent = 'model unavailable';
    throw error;
  }
  return modelInfo;
})();
modelReady.catch(() => { /* surfaced on the badge and when analysing */ });

// ---------- routing ----------
const PAGES = ['home', 'analyze', 'models', 'dataset'];
const pageLoaders = {};
const pageLoaded = {};
function showPage(name) {
  if (!PAGES.includes(name)) name = 'home';
  $$('.navlink').forEach((link) => link.classList.toggle('on', link.dataset.page === name));
  $$('.page').forEach((page) => { page.hidden = page.id !== `page-${name}`; });
  if (pageLoaders[name] && (!pageLoaded[name] || name === 'dataset')) { pageLoaded[name] = true; pageLoaders[name](); }
  if (location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', () => showPage(location.hash.slice(1)));
document.addEventListener('click', (event) => {
  const link = event.target.closest('[data-page]');
  if (!link) return;
  event.preventDefault();
  showPage(link.dataset.page);
});

// Server-only features are visible in api mode, and in cloud mode once someone is signed in.
function applyContributionVisibility() {
  const enabled = contributionsEnabled();
  $$('.server-only').forEach((el) => { el.hidden = !enabled || (el.id === 'feedback-card' && !(run && run.result && run.result.contribution)); });
  const prompt = $('#signin-prompt');
  if (prompt) prompt.hidden = !CLOUD || enabled;
}

function startApp() {
  applyContributionVisibility();
  showPage(location.hash.slice(1) || 'home');
}
