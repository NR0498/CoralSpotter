"""Assemble a static, Vercel-ready CoralSpotter site that runs the model in the visitor's browser.

  python rebuild/build_web.py [--bundle rebuild/production/model] [--output rebuild/web-dist]
  cd rebuild/web-dist && vercel deploy            # or: python -m http.server 8780 (local check)

Contents: the dashboard (browser mode), browser-inference.js, the ONNX bundle (model/), the
dashboard-data export and production.json (data/), and vercel.json. No server code is deployed:
photos are analysed client-side with onnxruntime-web and never uploaded. Contributions,
feedback and mask correction need serve.py and are disabled in this build.
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORT_VERSION = '1.20.1'   # matches the Python onnxruntime used to verify the bundle
ORT_BASE = f'https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/'


def default_bundle():
    production = ROOT / 'production' / 'model'
    if (production / 'model.onnx').is_file():
        return production
    runs = json.loads((ROOT / 'dashboard-data' / 'runs.json').read_text())
    candidate = ROOT / 'onnx' / runs['candidate_run']
    if not (candidate / 'model.onnx').is_file():
        raise SystemExit(f'No ONNX bundle found; run promote.py or export_onnx.py for {runs["candidate_run"]}')
    return candidate


def build(bundle, output):
    if output.exists():
        shutil.rmtree(output)
    (output / 'model').mkdir(parents=True)
    for name in ('app.js', 'style.css', 'browser-inference.js'):
        shutil.copy2(ROOT / 'dashboard' / name, output / name)
    for name in ('model.onnx', 'model.json'):
        shutil.copy2(bundle / name, output / 'model' / name)
    shutil.copytree(ROOT / 'dashboard-data', output / 'data')
    production = ROOT / 'production' / 'production.json'
    if production.is_file():
        shutil.copy2(production, output / 'data' / 'production.json')
    config = {'mode': 'browser', 'dataBase': 'data/', 'productionUrl': 'data/production.json', 'modelBase': 'model/',
              'ortBase': ORT_BASE}
    head = (f'<script>window.CORALSPOTTER_CONFIG = {json.dumps(config)};</script>\n'
            f'  <script src="{ORT_BASE}ort.min.js" defer></script>\n'
            '  <script src="browser-inference.js" defer></script>\n  <script src="app.js" defer></script>')
    html = (ROOT / 'dashboard' / 'index.html').read_text(encoding='utf-8')
    assert html.count('<script src="app.js" defer></script>') == 1
    (output / 'index.html').write_text(html.replace('<script src="app.js" defer></script>', head), encoding='utf-8')
    vercel = {'cleanUrls': True, 'headers': [
        {'source': '/model/(.*)', 'headers': [{'key': 'Cache-Control', 'value': 'public, max-age=86400, stale-while-revalidate=604800'}]},
        {'source': '/data/(.*)', 'headers': [{'key': 'Cache-Control', 'value': 'public, max-age=300'}]},
        {'source': '/(.*)', 'headers': [{'key': 'X-Content-Type-Options', 'value': 'nosniff'},
                                       {'key': 'Referrer-Policy', 'value': 'strict-origin-when-cross-origin'}]}]}
    (output / 'vercel.json').write_text(json.dumps(vercel, indent=2))
    model = json.loads((bundle / 'model.json').read_text())
    size = sum(f.stat().st_size for f in output.rglob('*') if f.is_file())
    return {'bundle': str(bundle), 'model_version': model['model']['model_version'], 'tta': model.get('tta', False),
            'files': sum(1 for f in output.rglob('*') if f.is_file()), 'megabytes': round(size / 1e6, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'web-dist')
    args = parser.parse_args()
    print(json.dumps(build(args.bundle or default_bundle(), args.output), indent=2))


if __name__ == '__main__':
    main()
