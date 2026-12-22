'use strict';
// Home: what CoralSpotter is, headline numbers, the pipeline, the category field guide, training story, limits.

const PIPELINE_STEPS = [
  ['Read the photo', 'Decode the file and turn phone photos upright.', 'EXIF transpose · RGB'],
  ['Resize', 'Shrink to the size the model was trained on.', '≤ 1024×512 · bilinear'],
  ['Normalise', 'Put colours on the scale the network learned.', '(x − μ) / σ · NCHW float32'],
  ['Run the model', 'Look at the photo and its mirror image.', 'DeepLabV3-MobileNetV3 · flip TTA'],
  ['Probabilities', 'How sure the model is, pixel by pixel.', 'softmax over 39 classes'],
  ['Label pixels', 'Pick the most likely category everywhere.', 'argmax → IDs 1–39'],
  ['Annotate', 'Mark each region and explain what it is.', 'areas · outlines · notes'],
];

async function loadHome() {
  const [production, runs, manifest] = await Promise.all([getProduction(), getRuns(), getManifest()]);
  await modelReady.catch(() => null);

  const v = production?.validation;
  const t = production?.test;
  const stats = [
    [pct(v?.mean_iou), 'Validation mean IoU', 'Used to choose the model'],
    [pct(t?.mean_iou), 'Test mean IoU', 'Scored once, after selection'],
    ['39', 'Categories', `${labels.filter((l) => l.is_coral).length || 19} of them coral types`],
    [BROWSER ? '44 MB' : (manifest?.dataset?.splits?.train ?? '1,517').toLocaleString(), BROWSER ? 'Model download' : 'Training photos',
      BROWSER ? 'Runs in your browser; photos stay on your device' : 'Coralscapes training split'],
  ];
  $('#home-stats').innerHTML = stats.map(([value, label, note]) => `
    <div class="stat"><span class="statnum">${esc(value)}</span><span class="statlabel">${esc(label)}</span><span class="muted small">${esc(note)}</span></div>`).join('');

  $('#home-steps').innerHTML = PIPELINE_STEPS.map(([title, text, tech], i) => `
    <div class="step"><span class="stepnum">${i + 1}</span><span class="steptitle">${esc(title)}</span>
      <span class="muted small">${esc(text)}</span><span class="mono muted tiny">${esc(tech)}</span></div>`).join('');

  // Field guide: every category, grouped, in the official palette.
  const byGroup = Object.fromEntries(CORAL_GUIDE.groups.map((g) => [g.key, []]));
  labels.forEach((l) => byGroup[CORAL_GUIDE.groupOf(l.id)].push(l));
  $('#home-guide').innerHTML = CORAL_GUIDE.groups.filter((g) => byGroup[g.key].length).map((g) => `
    <div class="guidecard">
      <span class="guidetitle">${esc(g.name)}</span><span class="muted tiny">${esc(g.note)}</span>
      <ul>${byGroup[g.key].map((l) => `<li title="${esc(CORAL_GUIDE.describe(l.id))}"><span class="swatch" style="background:${rgb(l.color)}"></span>${esc(l.name)}</li>`).join('')}</ul>
    </div>`).join('');

  // Training story: completed runs of 10+ epochs, oldest first, production highlighted.
  const story = runs.runs.filter((r) => r.complete !== false && r.epochs >= 10)
    .sort((a, b) => a.run_id.localeCompare(b.run_id));
  const best = Math.max(0.01, ...story.map((r) => r.best.mean_iou), v?.mean_iou || 0);
  const describeRun = (r) => [r.shuffle === 'global' ? 'global shuffle' : 'buffer shuffle', r.config.lr_schedule === 'poly' ? 'poly LR' : 'constant LR',
    r.config.class_weights !== 'none' ? 'class weights' : null].filter(Boolean).join(' · ');
  $('#home-story').innerHTML = story.map((r) => {
    const isProd = production && r.run_id === production.run_id;
    const value = isProd ? v.mean_iou : r.best.mean_iou;
    return `<div class="storyrow">
      <div class="row-between"><span>${esc(describeRun(r))}${isProd && production.tta ? ' · flip TTA' : ''}</span><span class="mono">${pct(value)}</span></div>
      <div class="bar"><div class="barfill${isProd ? ' best' : ''}" style="width:${(100 * value / best).toFixed(1)}%"></div></div>
      <span class="muted tiny mono">${esc(r.run_id)} · ${r.epochs} epochs${isProd ? ' · production' : ''}</span></div>`;
  }).join('') || '<p class="muted">No completed runs exported yet.</p>';

  if (manifest) $('#home-limits').innerHTML = manifest.limitations.map((l) => `<li>${esc(l)}</li>`).join('');
  const sheet = production && runs.runs.find((r) => r.run_id === production.run_id && r.has_examples)
    ? `${CONFIG.dataBase}examples/${production.run_id}/validation.jpg`
    : (runs.runs.filter((r) => r.has_examples).slice(-1)[0] ? `${CONFIG.dataBase}examples/${runs.runs.filter((r) => r.has_examples).slice(-1)[0].run_id}/validation.jpg` : null);
  if (sheet) {
    $('#home-hero-figure').innerHTML = `<img src="${sheet}" alt="Validation photos beside their human annotations and the model's predictions">
      <figcaption class="muted tiny">Validation photos · human annotation · model prediction</figcaption>`;
  }
}
pageLoaders.home = loadHome;
