"""Resumable training (F09): an interrupted run resumed from last.pt must equal an uninterrupted run."""
import json
import random
import sys

import pytest
import torch

import train
from global_loader_prototype import build_cache
from test_global_loader import records


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Conv2d(3, 39, 1)

    def forward(self, x):
        logits = self.head(x)
        return {'out': logits, 'aux': logits}


class Crash(RuntimeError):
    pass


def random_sample(row, crop, augment):
    # Depends on both torch and Python RNG so restoring RNG state is actually exercised.
    x = torch.rand(3, 32, 32) + random.random()
    return x, torch.randint(0, 39, (32, 32))


def setup(tmp_path, monkeypatch, crash_on_call=None):
    cache = tmp_path.parent / 'cache.sqlite3'
    if not cache.exists():
        build_cache(records(4), cache, 'r', 4)
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / 'audit-report.json').write_text(json.dumps({'passed_structural_checks': True, 'revision': 'r', 'splits': {'train': {'images': 4}}}))
    (tmp_path / 'tiny-report.json').write_text('{"passed": true}')
    (tmp_path / 'id2label.json').write_text(json.dumps({str(i): str(i) for i in range(1, 40)}))
    calls = {'n': 0}

    def evaluate(model, *args, **kwargs):
        calls['n'] += 1
        if calls['n'] == crash_on_call:
            raise Crash('simulated interruption')
        return {'mean_iou': float(model.head.weight.abs().sum()) % 1, 'coral_precision': None, 'coral_recall': 0.0}

    monkeypatch.setattr(train, 'ROOT', tmp_path)
    monkeypatch.setattr(train, 'DATA', tmp_path)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.hub, 'set_dir', lambda path: None)
    monkeypatch.setattr(train, 'build_model', lambda pretrained: TinyNet())
    monkeypatch.setattr(train, 'sample', random_sample)
    monkeypatch.setattr(train, 'rows', lambda split: iter(()))
    monkeypatch.setattr(train, 'evaluate', evaluate)
    return cache


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, 'argv', ['train.py', *argv])
    train.main()


def folder(root):
    return next((root / 'artifacts').iterdir())


def comparable(history):
    drop = {'epoch_seconds', 'elapsed_seconds'}
    return [{k: v for k, v in record.items() if k not in drop} for record in history]


def assert_same_run(a, b):
    last_a = torch.load(a / 'last.pt', weights_only=True)
    last_b = torch.load(b / 'last.pt', weights_only=True)
    for key in last_a['model']:
        assert torch.equal(last_a['model'][key], last_b['model'][key]), key
    assert comparable(last_a['history']) == comparable(last_b['history'])
    assert comparable(json.loads((a / 'history.json').read_text())) == comparable(json.loads((b / 'history.json').read_text()))
    best_a = torch.load(a / 'best.pt', weights_only=True)['state_dict']
    best_b = torch.load(b / 'best.pt', weights_only=True)['state_dict']
    assert all(torch.equal(best_a[k], best_b[k]) for k in best_a)


COMMON = ['--shuffle', 'global', '--crop', '32', '--batch-size', '2', '--seed', '7']


def test_interrupted_poly_run_resumes_exactly(tmp_path, monkeypatch):
    cache = setup(tmp_path / 'a', monkeypatch)
    run(monkeypatch, *COMMON, '--global-cache', str(cache), '--epochs', '3', '--lr-schedule', 'poly', '--warmup-steps', '1')
    uninterrupted = folder(tmp_path / 'a')

    setup(tmp_path / 'b', monkeypatch, crash_on_call=2)   # dies during epoch 2 validation
    with pytest.raises(Crash):
        run(monkeypatch, *COMMON, '--global-cache', str(cache), '--epochs', '3', '--lr-schedule', 'poly', '--warmup-steps', '1')
    interrupted = folder(tmp_path / 'b')
    assert torch.load(interrupted / 'last.pt', weights_only=True)['completed_epochs'] == 1
    setup(tmp_path / 'b', monkeypatch)
    run(monkeypatch, '--resume', str(interrupted / 'last.pt'))
    assert_same_run(uninterrupted, interrupted)
    history = json.loads((interrupted / 'history.json').read_text())
    assert [r['epoch'] for r in history] == [1, 2, 3]
    assert history[-1]['learning_rate_end'] < history[0]['learning_rate_end']   # poly decayed
    assert json.loads((interrupted / 'run-config.json').read_text())['resumes'][0]['from_epoch'] == 1


def test_constant_run_can_be_extended_to_match_a_longer_run(tmp_path, monkeypatch):
    cache = setup(tmp_path / 'a', monkeypatch)
    run(monkeypatch, *COMMON, '--global-cache', str(cache), '--epochs', '3')
    setup(tmp_path / 'b', monkeypatch)
    run(monkeypatch, *COMMON, '--global-cache', str(cache), '--epochs', '2')
    shorter = folder(tmp_path / 'b')
    run(monkeypatch, '--resume', str(shorter / 'last.pt'), '--epochs', '3')
    assert_same_run(folder(tmp_path / 'a'), shorter)


def test_resume_refuses_unsafe_requests(tmp_path, monkeypatch):
    cache = setup(tmp_path / 'a', monkeypatch)
    run(monkeypatch, *COMMON, '--global-cache', str(cache), '--epochs', '2', '--lr-schedule', 'poly')
    last = folder(tmp_path / 'a') / 'last.pt'
    with pytest.raises(SystemExit):
        run(monkeypatch, '--resume', str(last), '--epochs', '3')          # would change poly schedule
    with pytest.raises(SystemExit):
        run(monkeypatch, '--resume', str(last))                           # already complete


def test_lr_factor_schedules():
    assert train.lr_factor(500, 1000, 0, 'constant') == 1.0
    assert train.lr_factor(0, 1000, 10, 'poly') == pytest.approx(0.1)
    assert train.lr_factor(9, 1000, 10, 'poly') == pytest.approx(1.0)
    assert train.lr_factor(10, 1000, 10, 'poly') == pytest.approx(1.0)
    assert train.lr_factor(505, 1000, 10, 'poly') == pytest.approx(0.5 ** 0.9)
    assert train.lr_factor(1000, 1000, 10, 'poly') == 0.0
    assert train.lr_factor(5000, 1000, 10, 'poly') == 0.0
