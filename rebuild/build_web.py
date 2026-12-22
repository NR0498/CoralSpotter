"""Assemble a Vercel-ready CoralSpotter site that runs the model in the visitor's browser.

  python rebuild/build_web.py [--bundle rebuild/production/model] [--output rebuild/web-dist]
  python rebuild/build_web.py --cloud --clerk-publishable-key pk_... --clerk-script-url https://.../clerk.browser.js
  cd rebuild/web-dist && vercel deploy            # or: python -m http.server 8780 (local check, static mode)

Static mode: the dashboard (browser mode), the ONNX bundle (model/), the dashboard-data export and
production.json (data/), and vercel.json. Photos are analysed client-side and never uploaded.

Cloud mode (--cloud) adds sign-in and hosted contributions: Clerk in the page, and the FastAPI backend
from rebuild/cloud as a Vercel Python function (api/index.py + api/_lib, requirements.txt, /api rewrite).
Secrets are never written into the build; set them as Vercel environment variables (see rebuild/cloud/README.md).
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORT_VERSION = '1.20.1'   # matches the Python onnxruntime used to verify the bundle
ORT_BASE = f'https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/'
CLOUD_MODULES = ('__init__.py', 'app.py', 'clerk_auth.py', 'media.py', 'supabase_store.py', 'labels.json')


def default_bundle():
    production = ROOT / 'production' / 'model'
    if (production / 'model.onnx').is_file():
        return production
    runs = json.loads((ROOT / 'dashboard-data' / 'runs.json').read_text())
    candidate = ROOT / 'onnx' / runs['candidate_run']
    if not (candidate / 'model.onnx').is_file():
        raise SystemExit(f'No ONNX bundle found; run promote.py or export_onnx.py for {runs["candidate_run"]}')
    return candidate


def build(bundle, output, cloud=None):
    """cloud: None for the static site, or {'clerkPublishableKey': ..., 'clerkScriptUrl': ...}."""
    if cloud is not None:
        if not str(cloud.get('clerkPublishableKey', '')).startswith('pk_'):
            raise SystemExit('--cloud needs --clerk-publishable-key (pk_test_... or pk_live_...)')
        if not str(cloud.get('clerkScriptUrl', '')).startswith('https://'):
            raise SystemExit('--cloud needs --clerk-script-url copied from the Clerk Dashboard (https://...)')
    if output.exists():
        shutil.rmtree(output)
    (output / 'model').mkdir(parents=True)
    for source in sorted((ROOT / 'dashboard').glob('*')):
        if source.suffix in ('.js', '.css') and not source.name.startswith('_'):
            shutil.copy2(source, output / source.name)
    for name in ('model.onnx', 'model.json'):
        shutil.copy2(bundle / name, output / 'model' / name)
    shutil.copytree(ROOT / 'dashboard-data', output / 'data')
    production = ROOT / 'production' / 'production.json'
    if production.is_file():
        shutil.copy2(production, output / 'data' / 'production.json')
    config = {'mode': 'browser', 'dataBase': 'data/', 'productionUrl': 'data/production.json', 'modelBase': 'model/',
              'ortBase': ORT_BASE}
    if cloud is not None:
        config['cloud'] = {'apiBase': '/api', 'clerkPublishableKey': cloud['clerkPublishableKey'], 'clerkScriptUrl': cloud['clerkScriptUrl']}
    marker = '<!-- coralspotter:config -->'
    head = (f'<script>window.CORALSPOTTER_CONFIG = {json.dumps(config)};</script>\n'
            f'  <script src="{ORT_BASE}ort.min.js" defer></script>')
    html = (ROOT / 'dashboard' / 'index.html').read_text(encoding='utf-8')
    if html.count(marker) != 1:
        raise SystemExit(f'dashboard/index.html must contain exactly one {marker}')
    (output / 'index.html').write_text(html.replace(marker, head), encoding='utf-8')
    vercel = {'cleanUrls': True, 'headers': [
        {'source': '/model/(.*)', 'headers': [{'key': 'Cache-Control', 'value': 'public, max-age=86400, stale-while-revalidate=604800'}]},
        {'source': '/data/(.*)', 'headers': [{'key': 'Cache-Control', 'value': 'public, max-age=300'}]},
        {'source': '/(.*)', 'headers': [{'key': 'X-Content-Type-Options', 'value': 'nosniff'},
                                       {'key': 'Referrer-Policy', 'value': 'strict-origin-when-cross-origin'}]}]}
    if cloud is not None:
        lib = output / 'api' / '_lib'
        lib.mkdir(parents=True)
        for name in CLOUD_MODULES:
            shutil.copy2(ROOT / 'cloud' / name, lib / name)
        shutil.copy2(ROOT / 'cloud' / 'vercel_index.py', output / 'api' / 'index.py')
        shutil.copy2(ROOT / 'cloud' / 'requirements.txt', output / 'requirements.txt')
        vercel['rewrites'] = [{'source': '/api/(.*)', 'destination': '/api/index'}]
        vercel['headers'].insert(0, {'source': '/api/(.*)', 'headers': [{'key': 'Cache-Control', 'value': 'no-store'}]})
    (output / 'vercel.json').write_text(json.dumps(vercel, indent=2))
    model = json.loads((bundle / 'model.json').read_text())
    size = sum(f.stat().st_size for f in output.rglob('*') if f.is_file())
    return {'bundle': str(bundle), 'model_version': model['model']['model_version'], 'tta': model.get('tta', False),
            'cloud': cloud is not None, 'files': sum(1 for f in output.rglob('*') if f.is_file()), 'megabytes': round(size / 1e6, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'web-dist')
    parser.add_argument('--cloud', action='store_true', help='Include Clerk sign-in and the hosted contributions API')
    parser.add_argument('--clerk-publishable-key', default='')
    parser.add_argument('--clerk-script-url', default='', help='Exact ClerkJS script URL from the Clerk Dashboard')
    args = parser.parse_args()
    cloud = {'clerkPublishableKey': args.clerk_publishable_key, 'clerkScriptUrl': args.clerk_script_url} if args.cloud else None
    print(json.dumps(build(args.bundle or default_bundle(), args.output, cloud), indent=2))


if __name__ == '__main__':
    main()
