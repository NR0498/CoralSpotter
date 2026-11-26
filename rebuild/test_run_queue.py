import json

import torch

import run_queue


def make_run(root, name, config, completed=None):
    folder = root / 'artifacts' / name
    folder.mkdir(parents=True)
    (folder / 'run-config.json').write_text(json.dumps({'config': config}))
    if completed is not None:
        torch.save({'completed_epochs': completed}, folder / 'last.pt')
    return folder


def test_matching_uses_historical_defaults_and_skips_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(run_queue, 'ROOT', tmp_path)
    wanted = dict(run_queue.EXPERIMENTS[1][1])
    old = {k: v for k, v in run_queue.BASE.items()}                      # pre-schedule run: no lr keys
    make_run(tmp_path, '20260101-000000', old, 20)
    make_run(tmp_path, '20260102-000000', {**wanted, 'smoke': True}, 2)
    assert run_queue.find_run(wanted) is None
    target = make_run(tmp_path, '20260103-000000', wanted, 7)
    assert run_queue.find_run(wanted) == target and run_queue.progress(target) == 7
    assert run_queue.find_run({**run_queue.BASE, 'lr_schedule': 'constant'}).name == '20260101-000000'


def test_command_resumes_when_last_checkpoint_exists(tmp_path):
    wanted = run_queue.EXPERIMENTS[0][1]
    folder = make_run(tmp_path, '20260103-000000', wanted, 3)
    assert run_queue.command(wanted, folder)[-2:] == ['--resume', str(folder / 'last.pt')]
    fresh = run_queue.command(wanted, None)
    assert '--resume' not in fresh and fresh[fresh.index('--class-weights') + 1] == 'none'
