'use strict';
// Loaded last: every page module has registered its loader.
if (BROWSER && !CLOUD) {
  $('#privacy-note').textContent = 'Runs entirely in your browser: the photo is not uploaded or stored. The first analysis downloads the model (about 44 MB) once. Underwater survey photos work best.';
}
startApp();
if (!BROWSER) refreshCount();
if (CLOUD) $('#privacy-note').textContent = 'Analysis runs in your browser. Contributed photos are re-encoded without location or camera data and stored privately; nothing is used for training until a reviewer accepts it.';
