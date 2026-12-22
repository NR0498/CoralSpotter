"""Growing-dataset loop: contribution export -> train.py --extra-train."""
import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

import train
from contributions import ContributionStore, DatasetIndex, fingerprint, pixel_digest, strip_metadata
from inference_core import load_image
from test_resume import COMMON, folder, run, setup


def photo_bytes(seed, size=(240, 160)):
    rng = np.random.default_rng(seed)
    buffer = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(buffer, format='PNG')
    return buffer.getvalue()


def empty_index():
    return DatasetIndex({'validation': set()}, {'validation': np.zeros((0, 32, 32, 3), np.float32)})


def test_mix_extra_streams_keeps_base_order_and_is_seeded():
    base = [f'b{i}' for i in range(50)]
    extra = ['x0', 'x1', 'x2']
    mixed = list(train.mix_extra(iter(base), len(base), extra, epoch=0, seed=42))
    assert [r for r in mixed if r.startswith('b')] == base
    assert sorted(r for r in mixed if r.startswith('x')) == extra
    assert mixed == list(train.mix_extra(iter(base), len(base), extra, epoch=0, seed=42))
    assert mixed != list(train.mix_extra(iter(base), len(base), extra, epoch=1, seed=42))
    short = list(train.mix_extra(iter(base[:5]), len(base), extra, epoch=0, seed=42))   # base ends early
    assert sorted(short) == sorted(base[:5] + extra)
    assert list(train.mix_extra(iter(base), len(base), [], 0, 42)) == base


def test_export_excludes_dataset_duplicates_and_ignores_wrong_categories(predictor, tmp_path):
    store = ContributionStore(tmp_path / 'store')
    ids, images = [], []
    for seed in range(3):
        image = load_image(photo_bytes(seed))
        images.append(image)
        ids.append(store.add(image, predictor.predict(image), predictor.palette)[0])
        store.review(ids[-1], 'accepted')
    # Item 1 is an exact copy of a "validation" image; item 2 is a JPEG re-encode of a "test" image.
    jpeg = io.BytesIO()
    images[2].save(jpeg, format='JPEG', quality=70)
    reencoded = Image.open(io.BytesIO(jpeg.getvalue())).convert('RGB')
    index = DatasetIndex({'validation': {pixel_digest(strip_metadata(images[1]))}, 'test': set()},
                         {'validation': np.zeros((0, 32, 32, 3), np.float32), 'test': fingerprint(reencoded)[None]})
    first = np.asarray(Image.open(store.folder(ids[0]) / 'pseudo_label.png'))
    wrong = int(np.bincount(first.ravel()).argmax())
    store.feedback(ids[0], rating='partly', wrong_category_ids=[wrong])
    manifest = store.export(tmp_path / 'out', dataset_index=index)
    assert manifest['items'] == 1
    assert manifest['dataset_duplicate_check']['excluded']['validation_exact'] == 1
    assert manifest['dataset_duplicate_check']['excluded']['test_near'] == 1
    assert manifest['wrong_category_pixels_set_unlabelled'] == int((first == wrong).sum())
    rows, provenance = train.load_extra_training([tmp_path / 'out'])
    label = Image.open(io.BytesIO(rows[0]['label']['bytes']))
    image = Image.open(io.BytesIO(rows[0]['image']['bytes']))
    assert label.size == image.size and wrong not in np.unique(np.asarray(label))
    assert provenance[0]['label_source'] == 'model_pseudo_label' and provenance[0]['items'] == 1
    store.close()


def test_loader_refuses_exports_without_duplicate_check(tmp_path):
    (tmp_path / 'data').mkdir()
    with pytest.raises(ValueError, match='manifest'):
        train.load_extra_training([tmp_path])
    (tmp_path / 'manifest.json').write_text(json.dumps({'items': 0, 'label_source': 'model_pseudo_label'}))
    with pytest.raises(ValueError, match='duplicate check'):
        train.load_extra_training([tmp_path])


def test_cli_trains_on_extra_rows_and_records_provenance(predictor, tmp_path, monkeypatch):
    store = ContributionStore(tmp_path / 'store')
    for seed in range(2):
        image = load_image(photo_bytes(seed))
        store.review(store.add(image, predictor.predict(image), predictor.palette)[0], 'accepted')
    store.export(tmp_path / 'export', dataset_index=empty_index())
    store.close()
    cache = setup(tmp_path / 'a', monkeypatch)
    seen = []

    def recording_sample(row, crop, augment):
        seen.append(row['image']['path'])
        return torch.ones(3, 32, 32), torch.zeros(32, 32, dtype=torch.long)

    monkeypatch.setattr(train, 'sample', recording_sample)
    run(monkeypatch, *COMMON, '--global-cache', str(cache), '--epochs', '1', '--extra-train', str(tmp_path / 'export'))
    run_folder = folder(tmp_path / 'a')
    config = json.loads((run_folder / 'run-config.json').read_text())
    extra = config['data_order']['extra_train']
    assert extra['items'] == 2 and extra['sources'][0]['label_source'] == 'model_pseudo_label'
    assert sum(path.endswith('.png') and len(path) == 36 for path in seen) == 2       # both contributed photos used
    history = json.loads((run_folder / 'history.json').read_text())
    assert history[0]['optimizer_updates'] + history[0]['amp_skipped_updates'] == 3     # (4 + 2) / batch 2
