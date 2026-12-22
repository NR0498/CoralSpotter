import json

import pytest
import torch

from export_dashboard_data import class_stats, export


def confusion(diagonal):
    cm = [[0] * 39 for _ in range(39)]
    cm[2][2] = diagonal   # raw ID 3 (coral) correct
    cm[2][4] = 10         # coral predicted as raw ID 5 (sand)
    cm[4][4] = 30
    return cm


def run(folder, mean_ious, checkpoint_iou=None):
    folder.mkdir(parents=True)
    history = [{'epoch': i + 1, 'mean_loss': 1.0 / (i + 1), 'mean_iou': v, 'coral_precision': 0.9,
                'coral_recall': 0.5, 'elapsed_seconds': 10.0 * (i + 1), 'confusion_matrix': confusion(10 * (i + 1))}
               for i, v in enumerate(mean_ious)]
    (folder / 'history.json').write_text(json.dumps(history))
    if checkpoint_iou is not None:
        torch.save({'metadata': {'architecture': 'arch', 'config': {'tiny': False, 'epochs': len(mean_ious)},
                                 'evaluation': {'mean_iou': checkpoint_iou}, 'release_approved': False}},
                   folder / 'best.pt')


def test_class_stats_axes():
    stats = class_stats(confusion(10))
    assert stats['iou'][2] == 0.5 and stats['recall'][2] == 0.5 and stats['precision'][2] == 1
    assert stats['iou'][0] is None and stats['pixel_accuracy'] == 40 / 50


def test_export_selects_first_strict_best_and_skips_tiny(tmp_path):
    artifacts = tmp_path / 'artifacts'
    run(artifacts / '20260101-000000', [0.1, 0.3, 0.3, 0.2], checkpoint_iou=0.3)
    run(artifacts / '20260102-000000', [0.05])
    run(artifacts / 'tiny', [0.9])
    manifest = export(artifacts, tmp_path / 'out')
    runs = json.loads((tmp_path / 'out' / 'runs.json').read_text())
    assert manifest['run_count'] == 2 and runs['candidate_run'] == '20260101-000000'
    first = runs['runs'][0]
    assert first['best_epoch'] == 2 and first['config']['shuffle'] == 'buffer'
    detail = json.loads((tmp_path / 'out' / 'runs' / '20260101-000000.json').read_text())
    assert [c['epoch'] for c in detail['curves']] == [1, 2, 3, 4]
    coral = detail['best_classes'][2]
    assert coral['is_coral'] and coral['recall'] == 2 / 3
    assert len(json.loads((tmp_path / 'out' / 'labels.json').read_text())) == 39


def test_export_rejects_checkpoint_history_mismatch(tmp_path):
    run(tmp_path / 'artifacts' / '20260101-000000', [0.1, 0.3], checkpoint_iou=0.1)
    with pytest.raises(ValueError, match='do not match'):
        export(tmp_path / 'artifacts', tmp_path / 'out')
