import io
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from audit_dataset import decode
from contributions import ContributionStore, DatasetIndex
from promote import check_criteria
from serve import create_app


def jpeg_with_gps(seed=0, size=(240, 160)):
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x8825] = {2: (1.0, 2.0, 3.0)}   # GPS IFD
    exif[0x010F] = 'CameraMaker'
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', exif=exif)
    return buffer.getvalue()


def empty_index():
    return DatasetIndex({'validation': set()}, {'validation': np.zeros((0, 32, 32, 3), np.float32)})


@pytest.fixture
def store(tmp_path):
    s = ContributionStore(tmp_path / 'store')
    yield s
    s.close()


def test_add_strips_metadata_dedupes_and_tracks_feedback(store, predictor):
    from inference_core import load_image
    image = load_image(jpeg_with_gps())
    prediction = predictor.predict(image)
    item_id, created = store.add(image, prediction, predictor.palette)
    assert created
    again, created_again = store.add(load_image(jpeg_with_gps()), prediction, predictor.palette)
    assert again == item_id and not created_again
    item = store.get(item_id)
    assert item['times_submitted'] == 2 and item['status'] == 'unreviewed'
    saved = Image.open(store.folder(item_id) / 'photo.png')
    assert not saved.getexif() and 'exif' not in saved.info
    labels = np.asarray(Image.open(store.folder(item_id) / 'pseudo_label.png'))
    assert (labels == prediction.label_map).all()
    updated = store.feedback(item_id, rating='partly', wrong_category_ids=[5, 3, 5], notes='x' * 5000, depth_m=12)
    assert updated['wrong_category_ids'] == [3, 5] and len(updated['notes']) == 2000 and updated['depth_m'] == 12
    with pytest.raises(ValueError):
        store.feedback(item_id, rating='great')
    with pytest.raises(ValueError):
        store.feedback(item_id, wrong_category_ids=[40])
    with pytest.raises(KeyError):
        store.get('../../etc/passwd')
    stats = store.stats()
    assert stats['total'] == 1 and stats['submissions'] == 2 and stats['by_rating']['partly'] == 1


def test_export_includes_only_accepted_and_is_decodable(store, predictor, tmp_path):
    from inference_core import load_image
    ids = []
    for seed in range(3):
        image = load_image(jpeg_with_gps(seed))
        ids.append(store.add(image, predictor.predict(image), predictor.palette)[0])
    store.review(ids[0], 'accepted')
    store.review(ids[1], 'rejected')
    manifest = store.export(tmp_path / 'out', dataset_index=empty_index())
    assert manifest['items'] == 1 and manifest['label_source'] == 'model_pseudo_label'
    table = pq.read_table(tmp_path / 'out' / 'data' / 'contributed-00000-of-00001.parquet').to_pylist()
    assert [row['contribution_id'] for row in table] == [ids[0]]
    photo, label = decode(table[0]['image']), decode(table[0]['label'])
    assert photo.size == label.size
    assert np.asarray(label).min() >= 1


def test_api_contribution_flow(predictor, tmp_path):
    store = ContributionStore(tmp_path / 'store')
    client = TestClient(create_app(predictor, store=store, production_dir=tmp_path / 'production'))
    files = {'file': ('reef.jpg', jpeg_with_gps(), 'image/jpeg')}
    not_kept = client.post('/predict?images=false', files=files).json()
    assert not_kept['contribution'] is None and client.get('/contributions/stats').json()['total'] == 0
    body = client.post('/predict?images=false&contribute=true', files=files).json()
    item_id = body['contribution']['id']
    assert body['contribution']['created'] is True
    response = client.post(f'/contributions/{item_id}/feedback', json={'rating': 'wrong', 'wrong_category_ids': [12], 'site': 'Reef A'})
    assert response.status_code == 200 and response.json()['site'] == 'Reef A'
    assert client.post(f'/contributions/{item_id}/feedback', json={'rating': 'nope'}).status_code == 422
    assert client.get(f'/contributions/{item_id}/thumb.jpg').headers['content-type'] == 'image/jpeg'
    assert client.get(f'/contributions/{item_id}/summary.json').status_code == 404      # not an allowed file
    assert client.get('/contributions/' + 'f' * 32).status_code == 404
    assert client.post(f'/contributions/{item_id}/review', json={'status': 'accepted'}).json()['status'] == 'accepted'
    assert [i['id'] for i in client.get('/contributions?status=accepted').json()['items']] == [item_id]
    assert client.get('/production').status_code == 404
    (tmp_path / 'production').mkdir()
    (tmp_path / 'production' / 'production.json').write_text(json.dumps({'run_id': 'r'}))
    assert client.get('/production').json() == {'run_id': 'r'}
    store.close()


CRITERIA = {'min_validation_mean_iou': 0.15, 'min_validation_coral_precision': 0.70, 'min_validation_coral_recall': 0.5,
            'min_test_mean_iou': 0.13, 'max_test_shortfall_below_validation': 0.04, 'min_onnx_label_agreement': 0.999,
            'must_not_regress_production': True}


def test_release_criteria():
    good_val = {'mean_iou': 0.2, 'coral_precision': 0.8, 'coral_recall': 0.6}
    checks = check_criteria(CRITERIA, good_val, {'mean_iou': 0.18}, 0.9999, None)
    assert all(c['passed'] for c in checks) and len(checks) == 6
    overfit = check_criteria(CRITERIA, good_val, {'mean_iou': 0.14}, 0.9999, None)
    assert [c['passed'] for c in overfit].count(False) == 1          # test 6 points below validation
    better_on_test = check_criteria(CRITERIA, good_val, {'mean_iou': 0.30}, 0.9999, None)
    assert all(c['passed'] for c in better_on_test)                  # test above validation is not overfitting
    legacy = {k: v for k, v in CRITERIA.items() if k != 'max_test_shortfall_below_validation'} | {'max_validation_test_mean_iou_gap': 0.04}
    assert all(c['passed'] for c in check_criteria(legacy, good_val, {'mean_iou': 0.18}, 0.9999, None))
    regress = check_criteria(CRITERIA, good_val, {'mean_iou': 0.18}, 0.9999, {'run_id': 'old', 'validation': {'mean_iou': 0.21}})
    assert not regress[-1]['passed'] and regress[-1]['description'].startswith('Not worse')


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return buffer.getvalue()


def test_human_correction_flow_and_export(predictor, tmp_path):
    from inference_core import load_image
    store = ContributionStore(tmp_path / 'store')
    client = TestClient(create_app(predictor, store=store))
    body = client.post('/predict?images=false&contribute=true', files={'file': ('r.jpg', jpeg_with_gps(), 'image/jpeg')}).json()
    item_id = body['contribution']['id']
    shape = np.asarray(Image.open(store.folder(item_id) / 'pseudo_label.png')).shape
    corrected = np.full(shape, 5, dtype=np.uint8)          # sand everywhere
    corrected[:10] = 0                                      # unsure band
    assert client.post(f'/contributions/{item_id}/label', content=png(np.zeros((5, 5), np.uint8)),
                       headers={'Content-Type': 'image/png'}).status_code == 422          # wrong size
    assert client.post(f'/contributions/{item_id}/label', content=png(np.full(shape, 40, np.uint8)),
                       headers={'Content-Type': 'image/png'}).status_code == 422          # bad value
    assert client.post(f'/contributions/{item_id}/label', content=b'nope',
                       headers={'Content-Type': 'image/png'}).status_code == 422
    rgba = np.dstack([corrected, corrected, corrected, np.full(shape, 255, np.uint8)])   # what the browser sends
    saved = client.post(f'/contributions/{item_id}/label', content=png(rgba), headers={'Content-Type': 'image/png'})
    assert saved.status_code == 200 and saved.json()['label_source'] == 'human_corrected'
    assert client.get('/contributions/stats').json()['by_label_source']['human_corrected'] == 1
    store.feedback(item_id, wrong_category_ids=[5])          # ignored for corrected items
    store.review(item_id, 'accepted')
    manifest = store.export(tmp_path / 'out', dataset_index=empty_index())
    assert manifest['label_source'] == 'human_corrected' and manifest['wrong_category_pixels_set_unlabelled'] == 0
    row = pq.read_table(tmp_path / 'out' / 'data' / 'contributed-00000-of-00001.parquet').to_pylist()[0]
    label = np.asarray(decode(row['label']))
    assert row['label_source'] == 'human_corrected' and set(np.unique(label)) == {0, 5}
    store.close()


def test_old_database_is_migrated(tmp_path):
    import sqlite3
    from contributions import SCHEMA
    (tmp_path / 'store').mkdir()
    old = sqlite3.connect(tmp_path / 'store' / 'contributions.sqlite3')
    old.executescript(SCHEMA)
    old.execute("INSERT INTO contributions (id, created_at, pixel_sha256, width, height, updated_at) VALUES ('a'||hex(randomblob(15)), 't', 'x', 1, 1, 't')")
    old.commit(); old.close()
    store = ContributionStore(tmp_path / 'store')
    assert store.stats()['by_label_source'] == {'model_pseudo_label': 1, 'human_corrected': 0}
    store.close()
