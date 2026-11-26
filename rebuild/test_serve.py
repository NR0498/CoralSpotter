import io
import json

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from serve import create_app


def png_bytes(width=200, height=100):
    buffer = io.BytesIO()
    Image.fromarray(np.full((height, width, 3), 90, dtype=np.uint8)).save(buffer, format='PNG')
    return buffer.getvalue()


def test_health_model_and_predict(predictor, tmp_path):
    (tmp_path / 'runs.json').write_text(json.dumps({'runs': []}))
    client = TestClient(create_app(predictor, tmp_path))
    assert client.get('/health').json()['status'] == 'ok'
    model = client.get('/model').json()
    assert len(model['labels']) == 39 and model['release_approved'] is False
    response = client.post('/predict', files={'file': ('reef.png', png_bytes(), 'image/png')})
    assert response.status_code == 200
    body = response.json()
    assert body['filename'] == 'reef.png' and body['input'] == {'width': 200, 'height': 100}
    assert body['images']['mask'].startswith('data:image/png;base64,')
    assert client.get('/dashboard-data/runs.json').json() == {'runs': []}


def test_predict_without_images_and_bad_input(predictor):
    client = TestClient(create_app(predictor))
    body = client.post('/predict?images=false', files={'file': ('a.png', png_bytes(), 'image/png')}).json()
    assert 'images' not in body
    bad = client.post('/predict', files={'file': ('a.txt', b'hello', 'text/plain')})
    assert bad.status_code == 422
    out_of_range = client.post('/predict?output_max_side=10', files={'file': ('a.png', png_bytes(), 'image/png')})
    assert out_of_range.status_code == 422
