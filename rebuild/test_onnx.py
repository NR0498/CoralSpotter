import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from export_onnx import export, verify
from serve import create_app


def photo(width=300, height=150, seed=1):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))


@pytest.fixture(scope='module')
def bundle(checkpoint, tmp_path_factory):
    output = tmp_path_factory.mktemp('onnx')
    predictor, _ = export(checkpoint, output)
    return predictor, output


def test_bundle_metadata_is_self_contained(bundle):
    _, output = bundle
    meta = json.loads((output / 'model.json').read_text())
    assert len(meta['labels']) == 39 and meta['inference_max_size'] == [256, 128]
    assert meta['model']['release_approved'] is False and len(meta['model']['onnx_sha256']) == 64


def test_onnx_matches_pytorch_and_keeps_summary_schema(bundle):
    from onnx_predict import OnnxPredictor
    predictor, output = bundle
    report = verify(predictor, output, [('a', photo()), ('b', photo(400, 300, 2))])
    assert report['min_label_agreement_same_resolution'] > 0.999
    assert report['max_confidence_abs_diff'] < 1e-4
    onnx_summary = OnnxPredictor(output).predict(photo()).summary
    torch_summary = predictor.predict(photo()).summary
    assert set(onnx_summary) == set(torch_summary)
    assert onnx_summary['runtime'] == 'onnxruntime' and torch_summary['runtime'] == 'pytorch'


def test_dynamic_input_sizes_and_output_cap(bundle):
    from onnx_predict import OnnxPredictor
    runtime = OnnxPredictor(bundle[1])
    assert runtime.predict(photo(100, 200)).label_map.shape == (128, 64)
    assert runtime.predict(photo(600, 300), output_max_side=128).label_map.shape == (64, 128)


def test_onnx_predictor_never_imports_torch(bundle):
    code = ('import sys; sys.path.insert(0, sys.argv[1]); import onnx_predict, serve; '
            'p = onnx_predict.OnnxPredictor(sys.argv[2]); '
            "assert 'torch' not in sys.modules and 'pyarrow' not in sys.modules, 'heavy import'")
    subprocess.run([sys.executable, '-I', '-c', code, str(Path(__file__).parent), str(bundle[1])], check=True)


def test_service_runs_on_onnx_backend(bundle):
    import io
    from onnx_predict import OnnxPredictor
    client = TestClient(create_app(OnnxPredictor(bundle[1])))
    buffer = io.BytesIO()
    photo().save(buffer, format='PNG')
    body = client.post('/predict', files={'file': ('r.png', buffer.getvalue(), 'image/png')}).json()
    assert body['runtime'] == 'onnxruntime' and body['images']['overlay'].startswith('data:image/jpeg')
    assert client.get('/model').json()['runtime'] == 'onnxruntime'


def test_tta_bundle_matches_pytorch_tta(checkpoint, tmp_path):
    from onnx_predict import OnnxPredictor
    predictor, bundle = export(checkpoint, tmp_path, tta=True)
    assert bundle['tta'] is True
    report = verify(predictor, tmp_path, [('a', photo())])
    assert report['min_label_agreement_same_resolution'] > 0.999
    plain = OnnxPredictor(tmp_path).predict(photo()).confidence
    assert plain.shape == (128, 256)


def test_tta_is_flip_equivariant(predictor):
    import torch
    from model import segment_logits
    x = torch.rand(1, 3, 64, 96)
    with torch.inference_mode():
        a = segment_logits(predictor.model, x, tta=True)
        b = segment_logits(predictor.model, torch.flip(x, dims=[3]), tta=True)
    assert torch.allclose(a, torch.flip(b, dims=[3]), atol=1e-5)
