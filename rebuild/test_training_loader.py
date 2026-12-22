import pytest
import hashlib
import json
import sys
import torch

import train
from global_loader_prototype import build_cache, GlobalTrainingCache
from test_global_loader import records


def test_global_training_dispatch_preserves_pairs_and_epoch_order(tmp_path):
    path = tmp_path / 'cache.sqlite3'
    build_cache(records(), path, 'r', 80)
    cache = GlobalTrainingCache(path, 'r', 80)
    try:
        expected = list(cache.rows(1, 123))
    finally:
        cache.close()
    assert list(train.training_rows('global', 1, 123, path, 'r', 80)) == expected
    with pytest.raises(ValueError, match='provenance'):
        list(train.training_rows('global', 1, 123, path, 'wrong', 80))


def test_buffer_dispatch_does_not_open_global_cache(monkeypatch):
    expected = list(records(2))
    monkeypatch.setattr(train, 'shuffled_rows', lambda: iter(expected))
    assert list(train.training_rows('buffer', 0, 42, 'missing', 'r', 2)) == expected
    with pytest.raises(ValueError, match='Unknown'):
        list(train.training_rows('invalid', 0, 42, 'missing', 'r', 2))


def test_global_cli_records_provenance_and_order(tmp_path, monkeypatch):
    path = tmp_path / 'cache.sqlite3'
    build_cache(records(2), path, 'r', 2)
    (tmp_path / 'audit-report.json').write_text(json.dumps({'passed_structural_checks': True, 'revision': 'r', 'splits': {'train': {'images': 2}}}))
    (tmp_path / 'tiny-report.json').write_text('{"passed": true}')
    (tmp_path / 'id2label.json').write_text(json.dumps({str(i): str(i) for i in range(1, 40)}))

    class TestModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Conv2d(3, 39, 1)

        def forward(self, x):
            logits = self.head(x)
            return {'out': logits, 'aux': logits}

    monkeypatch.setattr(train, 'ROOT', tmp_path)
    monkeypatch.setattr(train, 'DATA', tmp_path)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.hub, 'set_dir', lambda path: None)
    monkeypatch.setattr(train, 'build_model', lambda pretrained: TestModel())
    monkeypatch.setattr(train, 'sample', lambda row, crop, augment: (torch.ones(3, 32, 32), torch.zeros(32, 32, dtype=torch.long)))
    monkeypatch.setattr(train, 'rows', lambda split: iter(()))
    monkeypatch.setattr(train, 'evaluate', lambda *a, **kw: {'mean_iou': 0.1, 'coral_precision': None, 'coral_recall': 0.0})
    monkeypatch.setattr(sys, 'argv', ['train.py', '--shuffle', 'global', '--global-cache', str(path), '--epochs', '1', '--crop', '32'])
    train.main()
    folder = next((tmp_path / 'artifacts').iterdir())
    config = json.loads((folder / 'run-config.json').read_text())
    assert config['data_order']['method'] == 'global'
    assert config['data_order']['dataset_revision'] == 'r'
    order_bytes = (folder / 'order-epoch-001.json').read_bytes()
    order = json.loads(order_bytes)
    assert sorted(order['order_ids']) == [0, 1]
    checkpoint = torch.load(folder / 'best.pt', weights_only=True)
    assert checkpoint['metadata']['order_sha256'] == hashlib.sha256(order_bytes).hexdigest()
    assert checkpoint['metadata']['data_order'] == config['data_order']
    history = json.loads((folder / 'history.json').read_text())
    assert history[0]['optimizer_updates'] == 1
