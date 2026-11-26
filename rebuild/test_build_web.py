import json

import build_web


def test_static_build_is_browser_mode_and_self_contained(tmp_path, monkeypatch):
    root = tmp_path / 'rebuild'
    (root / 'dashboard').mkdir(parents=True)
    for name in ('app.js', 'style.css', 'browser-inference.js'):
        (root / 'dashboard' / name).write_text(f'// {name}')
    (root / 'dashboard' / 'index.html').write_text('<head><script src="app.js" defer></script></head><body></body>')
    (root / 'dashboard-data' / 'runs').mkdir(parents=True)
    (root / 'dashboard-data' / 'runs.json').write_text(json.dumps({'candidate_run': 'r1', 'runs': []}))
    bundle = root / 'onnx' / 'r1'
    bundle.mkdir(parents=True)
    (bundle / 'model.onnx').write_bytes(b'onnx')
    (bundle / 'model.json').write_text(json.dumps({'model': {'model_version': 'r1'}, 'tta': True}))
    monkeypatch.setattr(build_web, 'ROOT', root)
    out = tmp_path / 'dist'
    summary = build_web.build(build_web.default_bundle(), out)
    html = (out / 'index.html').read_text()
    config = json.loads(html.split('window.CORALSPOTTER_CONFIG = ')[1].split(';</script>')[0])
    assert config['mode'] == 'browser' and config['ortBase'].endswith(f'onnxruntime-web@{build_web.ORT_VERSION}/dist/')
    assert html.index('browser-inference.js') < html.index('src="app.js"') and html.count('src="app.js"') == 1
    assert (out / 'model' / 'model.onnx').read_bytes() == b'onnx' and (out / 'data' / 'runs.json').is_file()
    assert not (out / 'data' / 'production.json').exists()
    vercel = json.loads((out / 'vercel.json').read_text())
    assert any(h['source'] == '/model/(.*)' for h in vercel['headers'])
    assert summary['model_version'] == 'r1' and summary['tta'] is True
    (root / 'production' / 'model').mkdir(parents=True)                 # production bundle wins when present
    (root / 'production' / 'model' / 'model.onnx').write_bytes(b'prod')
    assert build_web.default_bundle() == root / 'production' / 'model'
