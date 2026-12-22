'use strict';
// Models: the production model and its release checks, every training run, curves and per-category IoU.

let curveChart = null;
async function loadModels() {
  const [runs, manifest, production] = await Promise.all([getRuns(), getManifest(), getProduction()]);
  await modelReady.catch(() => null);
  const productionRun = production?.run_id || runs.candidate_run;
  renderProduction(production);
  $('#runs-table').innerHTML = `
    <thead><tr><th>Run</th><th>Shuffle</th><th>LR</th><th>Class weights</th><th class="num">Epochs</th><th class="num">Best</th>
      <th class="num">Mean IoU</th><th class="num">Coral precision</th><th class="num">Coral recall</th><th class="num">Pixel acc.</th><th class="num">Classes &gt; 0</th></tr></thead>
    <tbody>${runs.runs.map((r) => `
      <tr class="${r.run_id === productionRun ? 'prod' : ''}">
        <td class="mono">${esc(r.run_id)}${r.run_id === productionRun ? ' ★' : ''}</td><td>${esc(r.shuffle)}</td><td>${esc(r.config.lr_schedule)}</td>
        <td>${esc(r.config.class_weights)}</td><td class="num">${r.epochs}</td><td class="num">${r.best_epoch}</td>
        <td class="num">${pct(r.best.mean_iou)}</td><td class="num">${pct(r.best.coral_precision)}</td><td class="num">${pct(r.best.coral_recall)}</td>
        <td class="num">${pct(r.best.pixel_accuracy)}</td><td class="num">${r.best.positive_iou_classes}/39</td></tr>`).join('')}</tbody>`;
  const details = await Promise.all(runs.runs.map((r) => api(`${CONFIG.dataBase}runs/${r.run_id}.json`).catch(() => null)));
  drawCurves(details.filter(Boolean), productionRun);
  const prodDetail = details.find((d) => d && d.run_id === productionRun);
  const perClass = production?.validation?.per_class_iou;
  drawClassBars((prodDetail?.best_classes || []).map((c) => ({ ...c, iou: perClass ? perClass[c.id - 1] : c.iou })));
  if (manifest) {
    $('#limitations').innerHTML = manifest.limitations.map((l) => `<li>${esc(l)}</li>`).join('');
    $('#citation').textContent = `Dataset: ${manifest.dataset.citation} · revision ${String(manifest.dataset.revision).slice(0, 10)}`;
  }
}
pageLoaders.models = loadModels;

function renderProduction(p) {
  const box = $('#production');
  if (!p) { box.innerHTML = '<p class="muted">No model has been promoted yet. Run <code>python rebuild/promote.py</code>.</p>'; return; }
  const v = p.validation;
  const t = p.test;
  box.innerHTML = `
    <p class="prodline"><span class="mono">${esc(p.run_id)}</span> · epoch ${p.epoch} · ${p.tta ? 'flip test-time augmentation' : 'single pass'} · ${esc(p.runtime)}
      <span class="tag ${p.release_approved ? 'ok' : 'bad'}">${p.release_approved ? 'meets release criteria' : 'does not meet release criteria'}</span></p>
    <div class="prodgrid">
      <div><b>${pct(v.mean_iou)}</b><span>validation mean IoU</span></div>
      <div><b>${pct(t?.mean_iou)}</b><span>test mean IoU (scored once)</span></div>
      <div><b>${pct(v.coral_precision)} / ${pct(v.coral_recall)}</b><span>validation coral precision / recall</span></div>
      <div><b>${pct(t?.coral_precision)} / ${pct(t?.coral_recall)}</b><span>test coral precision / recall</span></div>
      <div><b>${pct(v.pixel_accuracy)}</b><span>validation pixel accuracy</span></div>
    </div>
    <ul class="criteria">${p.criteria.map((c) => `<li class="${c.passed ? 'pass' : 'fail'}">${esc(c.description)} — ${esc(c.observed)}</li>`).join('')}</ul>
    <p class="muted tiny">Promoted ${esc(p.promoted_at)}. ${esc(p.note || '')}</p>`;
}

function drawCurves(details, productionRun) {
  const canvas = $('#curve-chart');
  if (!window.Chart) { canvas.replaceWith(Object.assign(document.createElement('p'), { className: 'muted', textContent: 'Chart library unavailable (offline?).' })); return; }
  const palette = ['#9aa892', '#7f9c84', '#5f8a6b', '#3f7a58', '#2b6a4a', '#1f5a3e', '#14472f'];
  if (curveChart) curveChart.destroy();
  Chart.defaults.font.family = '"IBM Plex Sans", system-ui, sans-serif';
  Chart.defaults.color = '#5b6b5f';
  curveChart = new Chart(canvas, {
    type: 'line',
    data: { datasets: details.map((d, i) => {
      const isProd = d.run_id === productionRun;
      return { label: d.run_id + (isProd ? ' ★' : ''),
        data: d.curves.map((c) => ({ x: c.epoch, y: c.mean_iou === null ? null : c.mean_iou * 100 })),
        borderColor: isProd ? '#d9b52b' : palette[i % palette.length], backgroundColor: isProd ? '#d9b52b' : palette[i % palette.length],
        borderWidth: isProd ? 3.5 : 1.5, pointRadius: 0, tension: 0.2, order: isProd ? 0 : 1 };
    }) },
    options: { parsing: false, interaction: { mode: 'nearest', intersect: false },
      scales: { x: { type: 'linear', title: { display: true, text: 'epoch' }, grid: { color: '#e6e2cf' } },
        y: { title: { display: true, text: 'validation mean IoU (%)' }, beginAtZero: true, grid: { color: '#e6e2cf' } } },
      plugins: { legend: { position: 'bottom', labels: { boxWidth: 10 } } } },
  });
}

function drawClassBars(classes) {
  const sorted = [...classes].sort((a, b) => (b.iou ?? -1) - (a.iou ?? -1));
  $('#class-bars').innerHTML = sorted.map((c) => {
    const color = labels.find((l) => l.id === c.id)?.color || [120, 120, 120];
    // A category with no validation pixels can only score 0 (or n/a); show it as not measured.
    const measured = c.iou !== null && c.iou !== undefined && c.annotated_pixels !== 0;
    return `<div class="hbar" title="${esc(c.name)}: IoU ${measured ? pct(c.iou) : 'not measured (no validation pixels)'}">
      <span class="label">${esc(c.name)}</span>
      <span class="track"><span class="fill" style="width:${measured ? (c.iou * 100).toFixed(1) : 0}%;background:${rgb(color)}"></span></span>
      <span class="num">${measured ? pct(c.iou, 0) : c.annotated_pixels === 0 ? 'not in val.' : 'n/a'}</span></div>`;
  }).join('');
}
