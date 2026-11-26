import json

import numpy as np
import pytest
import torch

import train
from test_resume import COMMON, folder, run, setup


def counts(values):
    return [999] + list(values) + [0] * (39 - len(values))   # raw ID 0 must be ignored


def test_inv_sqrt_weights_are_mean_one_capped_and_ordered():
    pixel = [10_000, 1_000, 100, 10, 1] + [500] * 34
    weights = np.array(train.class_weights(counts(pixel), 'inv-sqrt', 10.0))
    frequency = np.array(pixel, float) / sum(pixel)
    assert (frequency * weights).sum() == pytest.approx(1.0, abs=1e-9)
    assert weights.max() <= 10.0 + 1e-12
    assert list(weights[:5]) == sorted(weights[:5])            # rarer -> heavier
    uncapped = weights[weights < 10]
    ratio = uncapped / (1 / np.sqrt(frequency[weights < 10]))  # uncapped classes keep 1/sqrt(f) shape
    assert np.allclose(ratio, ratio[0])


def test_absent_class_gets_cap_and_none_scheme_returns_none():
    pixel = [100] * 38 + [0]
    weights = train.class_weights(counts(pixel), 'inv-sqrt', 5.0)
    assert weights[-1] == 5.0
    assert train.class_weights(counts(pixel), 'none', 5.0) is None
    with pytest.raises(ValueError):
        train.class_weights(counts(pixel), 'inv-sqrt', 0.5)


def add_pixel_counts(root):
    audit = json.loads((root / 'audit-report.json').read_text())
    audit['splits']['train']['pixel_counts_by_raw_id'] = counts([1000 * (i + 1) for i in range(39)])
    (root / 'audit-report.json').write_text(json.dumps(audit))


def test_weighted_run_records_weights_and_resume_guards_them(tmp_path, monkeypatch):
    cache = setup(tmp_path / 'a', monkeypatch)
    add_pixel_counts(tmp_path / 'a')
    captured = {}
    original = torch.nn.CrossEntropyLoss

    def spy(*args, **kwargs):
        captured['weight'] = kwargs.get('weight')
        return original(*args, **kwargs)

    monkeypatch.setattr(train.nn, 'CrossEntropyLoss', spy)
    run(monkeypatch, *COMMON, '--global-cache', str(cache), '--epochs', '1', '--class-weights', 'inv-sqrt')
    run_folder = folder(tmp_path / 'a')
    loss = json.loads((run_folder / 'run-config.json').read_text())['loss']
    assert loss['class_weights'] == 'inv-sqrt' and len(loss['weights_by_raw_id_1_to_39']) == 39
    assert torch.allclose(captured['weight'].cpu(), torch.tensor(loss['weights_by_raw_id_1_to_39']))
    best = torch.load(run_folder / 'best.pt', weights_only=True)
    assert best['metadata']['loss'] == loss
    # Changing the dataset counts behind a resumed run must be refused, not silently re-weighted.
    audit = json.loads((tmp_path / 'a' / 'audit-report.json').read_text())
    audit['splits']['train']['pixel_counts_by_raw_id'][5] += 10 ** 6
    (tmp_path / 'a' / 'audit-report.json').write_text(json.dumps(audit))
    with pytest.raises(RuntimeError, match='Class weights differ'):
        run(monkeypatch, '--resume', str(run_folder / 'last.pt'), '--epochs', '2')


def test_unweighted_default_is_unchanged(tmp_path, monkeypatch):
    cache = setup(tmp_path / 'a', monkeypatch)
    run(monkeypatch, *COMMON, '--global-cache', str(cache), '--epochs', '1')
    loss = json.loads((folder(tmp_path / 'a') / 'run-config.json').read_text())['loss']
    assert loss['class_weights'] == 'none' and loss['weights_by_raw_id_1_to_39'] is None
