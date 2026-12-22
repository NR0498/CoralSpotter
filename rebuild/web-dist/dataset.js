'use strict';
// Dataset: the growing, reviewed collection of photos analysed on this dashboard (server mode only).

let growthChart = null;
let galleryOffset = 0;

async function refreshCount() {
  if (!contributionsEnabled()) return;
  try { $('#dataset-count').textContent = (await contribApi('/contributions/stats')).total; } catch (_) { $('#dataset-count').textContent = '–'; }
}

async function loadDataset(reset = true) {
  if (BROWSER && !CLOUD) {
    $('#page-dataset').innerHTML = `<section class="wrap pagehead"><span class="eyebrow">Dataset</span><h1 class="h1">Contributions need the server</h1>
      <p class="lede">This public demo runs the model entirely in your browser, so photos never leave your device and nothing is stored.
      Contributing photos, feedback and mask corrections needs the CoralSpotter server (<code>python rebuild/serve.py</code>).</p></section>`;
    return;
  }
  if (CLOUD) await Auth.ready;
  if (!contributionsEnabled()) {
    $('#dataset-kpis').innerHTML = '<div class="card">Sign in to see the contributed dataset.</div>';
    $('#gallery').innerHTML = '';
    return;
  }
  let stats;
  try { stats = await contribApi('/contributions/stats'); } catch (error) {
    $('#dataset-kpis').innerHTML = `<div class="card">Contribution store unavailable: ${esc(error.message)}</div>`; return;
  }
  $('#dataset-count').textContent = stats.total;
  const kpi = (value, label) => `<div class="stat"><span class="statnum">${value}</span><span class="statlabel">${label}</span></div>`;
  $('#dataset-kpis').innerHTML = kpi(stats.total, 'photos contributed') + kpi(stats.by_label_source?.human_corrected ?? 0, 'masks corrected by people') +
    kpi(stats.by_status?.accepted ?? 0, 'accepted for training') + kpi(stats.by_status?.unreviewed ?? 0, 'awaiting review') +
    kpi(stats.with_feedback ?? 0, 'with feedback') + kpi(pct(stats.mean_coral_cover), 'mean predicted coral cover');
  const byRating = stats.by_rating || {};
  const max = Math.max(1, ...Object.values(byRating));
  const ratingNames = { correct: 'Mostly right', partly: 'Partly', wrong: 'Mostly wrong' };
  $('#rating-bars').innerHTML = Object.entries(byRating).map(([key, count]) => `
    <div class="hbar"><span class="label">${ratingNames[key]}</span><span class="track"><span class="fill" style="width:${(100 * count / max).toFixed(0)}%;background:var(--reef)"></span></span><span class="num">${count}</span></div>`).join('');
  if (window.Chart) {
    let running = 0;
    const points = (stats.daily || []).map((d) => ({ x: d.day, y: (running += d.count) }));
    if (growthChart) growthChart.destroy();
    growthChart = new Chart($('#growth-chart'), { type: 'line',
      data: { labels: points.map((p) => p.x), datasets: [{ label: 'total photos', data: points.map((p) => p.y), borderColor: '#2b6a4a',
        backgroundColor: 'rgba(240, 206, 72, .35)', fill: true, stepped: true, pointRadius: 3 }] },
      options: { scales: { y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: '#e6e2cf' } }, x: { grid: { color: '#e6e2cf' } } }, plugins: { legend: { display: false } } } });
  }
  if (reset) { galleryOffset = 0; $('#gallery').innerHTML = ''; }
  const status = $('#status-filter').value;
  const { items } = await contribApi(`/contributions?limit=24&offset=${galleryOffset}${status ? `&status=${status}` : ''}`);
  galleryOffset += items.length;
  $('#more').hidden = items.length < 24;
  $('#gallery').insertAdjacentHTML('beforeend', items.map(tile).join(''));
  if (!galleryOffset) $('#gallery').innerHTML = '<p class="muted">No photos yet — analyze one on the Analyze page.</p>';
}
pageLoaders.dataset = () => loadDataset(true);

function tile(item) {
  const ratingNames = { correct: 'rated right', partly: 'rated partly', wrong: 'rated wrong' };
  return `<div class="tile" data-id="${item.id}">
    <a href="${esc(contributionFileUrl(item, 'overlay.jpg') || '#')}" target="_blank" rel="noopener"><img loading="lazy" src="${esc(contributionFileUrl(item, 'thumb.jpg') || '')}" alt="Contributed reef photo"></a>
    <div class="meta">
      <div class="tags"><span class="tag ${item.status === 'accepted' ? 'ok' : item.status === 'rejected' ? 'bad' : ''}">${esc(item.status)}</span>
        ${item.rating ? `<span class="tag">${ratingNames[item.rating]}</span>` : ''}${item.label_source === 'human_corrected' ? '<span class="tag ok">corrected</span>' : ''}</div>
      <div class="muted tiny">coral ${pct(item.coral_cover)} · ${esc(item.created_at.replace('T', ' '))}</div>
      ${item.site ? `<div class="tiny">${esc(item.site)}${item.depth_m !== null ? ` · ${item.depth_m} m` : ''}</div>` : ''}
      ${canReview() ? '<div class="actions"><button data-review="accepted">Accept</button><button data-review="rejected">Reject</button></div>' : ''}
    </div></div>`;
}

if (!BROWSER || CLOUD) {
  $('#gallery').addEventListener('click', async (event) => {
    const button = event.target.closest('button[data-review]');
    if (!button) return;
    try {
      await contribApi(`/contributions/${button.closest('.tile').dataset.id}/review`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: button.dataset.review }) });
      loadDataset(true);
    } catch (error) { alert(`Review failed: ${error.message}`); }
  });
  $('#status-filter').addEventListener('change', () => loadDataset(true));
  $('#more').addEventListener('click', () => loadDataset(false));
}
if (CLOUD) Auth.onChange(() => { refreshCount(); if (!$('#page-dataset').hidden) loadDataset(true); });
