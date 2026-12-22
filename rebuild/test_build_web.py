import json
import os
import shutil
import subprocess
import sys

import pytest

import build_web

MODULES = ('categories.js', 'browser-inference.js', 'core.js', 'home.js', 'analyze.js', 'models.js', 'dataset.js', 'main.js')


def make_root(tmp_path, html='<head><!-- coralspotter:config -->\n<script src="core.js" defer></script></head><body></body>'):
    root = tmp_path / 'rebuild'
    (root / 'dashboard').mkdir(parents=True)
    for name in MODULES + ('style.css',):
        (root / 'dashboard' / name).write_text(f'// {name}')
    (root / 'dashboard' / '_harness.html').write_text('test only')
    (root / 'dashboard' / 'index.html').write_text(html)
    (root / 'dashboard-data' / 'runs').mkdir(parents=True)
    (root / 'dashboard-data' / 'runs.json').write_text(json.dumps({'candidate_run': 'r1', 'runs': []}))
    bundle = root / 'onnx' / 'r1'
    bundle.mkdir(parents=True)
    (bundle / 'model.onnx').write_bytes(b'onnx')
    (bundle / 'model.json').write_text(json.dumps({'model': {'model_version': 'r1'}, 'tta': True}))
    return root


def test_static_build_is_browser_mode_and_self_contained(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    monkeypatch.setattr(build_web, 'ROOT', root)
    out = tmp_path / 'dist'
    summary = build_web.build(build_web.default_bundle(), out)
    html = (out / 'index.html').read_text()
    config = json.loads(html.split('window.CORALSPOTTER_CONFIG = ')[1].split(';</script>')[0])
    assert config['mode'] == 'browser' and config['ortBase'].endswith(f'onnxruntime-web@{build_web.ORT_VERSION}/dist/')
    assert html.index('CORALSPOTTER_CONFIG') < html.index('ort.min.js') < html.index('core.js')   # config before modules
    assert '<!-- coralspotter:config -->' not in html
    assert all((out / name).is_file() for name in MODULES + ('style.css',))
    assert not (out / '_harness.html').exists()
    assert (out / 'model' / 'model.onnx').read_bytes() == b'onnx' and (out / 'data' / 'runs.json').is_file()
    assert not (out / 'data' / 'production.json').exists()
    vercel = json.loads((out / 'vercel.json').read_text())
    assert any(h['source'] == '/model/(.*)' for h in vercel['headers'])
    assert summary['model_version'] == 'r1' and summary['tta'] is True
    (root / 'production' / 'model').mkdir(parents=True)                 # production bundle wins when present
    (root / 'production' / 'model' / 'model.onnx').write_bytes(b'prod')
    assert build_web.default_bundle() == root / 'production' / 'model'


def test_build_refuses_index_without_config_marker(tmp_path, monkeypatch):
    root = make_root(tmp_path, html='<head></head><body></body>')
    monkeypatch.setattr(build_web, 'ROOT', root)
    with pytest.raises(SystemExit, match='coralspotter:config'):
        build_web.build(build_web.default_bundle(), tmp_path / 'dist')


def test_cloud_build_packages_a_working_api_function(tmp_path, monkeypatch):
    from test_cloud import PUBLIC_PEM
    real_cloud = build_web.ROOT / 'cloud'
    root = make_root(tmp_path)
    shutil.copytree(real_cloud, root / 'cloud', ignore=shutil.ignore_patterns('__pycache__'))
    monkeypatch.setattr(build_web, 'ROOT', root)
    with pytest.raises(SystemExit, match='publishable'):
        build_web.build(build_web.default_bundle(), tmp_path / 'bad', {'clerkPublishableKey': 'nope', 'clerkScriptUrl': 'https://x'})
    out = tmp_path / 'dist'
    cloud = {'clerkPublishableKey': 'pk_test_abc', 'clerkScriptUrl': 'https://example.clerk.accounts.dev/npm/clerk.browser.js'}
    assert build_web.build(build_web.default_bundle(), out, cloud)['cloud'] is True
    html = (out / 'index.html').read_text()
    config = json.loads(html.split('window.CORALSPOTTER_CONFIG = ')[1].split(';</script>')[0])
    assert config['cloud'] == {'apiBase': '/api', **cloud}
    vercel = json.loads((out / 'vercel.json').read_text())
    assert vercel['rewrites'] == [{'source': '/api/(.*)', 'destination': '/api/index'}]
    assert (out / 'requirements.txt').read_text().count('fastapi==') == 1
    assert not any(p.suffix == '.py' for p in out.glob('*.py')) and (out / 'api' / '_lib' / 'labels.json').is_file()
    browser_files = [p for p in out.iterdir() if p.is_file() and p.suffix in ('.html', '.js')]   # what visitors download
    served = ''.join(p.read_text(errors='ignore') for p in browser_files)
    assert browser_files and not any(s in served for s in ('SERVICE_ROLE', 'CLERK_SECRET', 'CLERK_JWT_KEY', 'sk_test', 'sk_live'))
    code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import index; "
            "from fastapi.testclient import TestClient; r = TestClient(index.app).get('/api/health'); "
            "assert r.json() == {'status': 'ok'}, r.text; "
            "assert TestClient(index.app).get('/api/me').status_code == 401; print('ok')")
    env = {**os.environ, 'SUPABASE_URL': 'https://proj.supabase.co', 'SUPABASE_SERVICE_ROLE_KEY': 'k',
           'CLERK_JWT_KEY': PUBLIC_PEM, 'CLERK_AUTHORIZED_PARTIES': 'https://site.example'}
    result = subprocess.run([sys.executable, '-I', '-c', code, str(out / 'api')], env=env, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == 'ok', result.stderr
