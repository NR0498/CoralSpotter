"""Run a fixed list of training experiments to completion; safe to re-run after any interruption.

  python rebuild/run_queue.py            # resumes incomplete runs, skips finished ones, starts missing ones
  python rebuild/run_queue.py --list     # show what each experiment maps to without running

An experiment is matched to an existing artifacts/<run> folder by its recorded configuration.
Incomplete runs continue exactly from last.pt (train.py --resume); nothing is restarted from scratch.
Progress is appended to artifacts/queue.log and each run's own artifacts/train-<name>.log.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
BASE = {'shuffle': 'global', 'epochs': 20, 'seed': 42, 'batch_size': 2, 'crop': 512}
EXPERIMENTS = [
    ('poly', {**BASE, 'lr_schedule': 'poly', 'warmup_steps': 500, 'class_weights': 'none'}),
    ('poly-weighted', {**BASE, 'lr_schedule': 'poly', 'warmup_steps': 500, 'class_weights': 'inv-sqrt'}),
]
DEFAULTS = {'lr_schedule': 'constant', 'warmup_steps': 0, 'class_weights': 'none', 'smoke': False, 'tiny': False}


def log(message):
    line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {message}'
    print(line, flush=True)
    with (ROOT / 'artifacts' / 'queue.log').open('a', encoding='utf-8') as handle:
        handle.write(line + '\n')


def matches(config, wanted):
    return all(config.get(key, DEFAULTS.get(key)) == value for key, value in wanted.items()) and not config.get('smoke') and not config.get('tiny')


def find_run(wanted):
    for folder in sorted((ROOT / 'artifacts').glob('2*-*')):
        record = folder / 'run-config.json'
        if record.is_file() and matches(json.loads(record.read_text())['config'], wanted):
            return folder
    return None


def progress(folder):
    last = folder / 'last.pt'
    if not last.is_file():
        return 0
    return torch.load(last, map_location='cpu', weights_only=True)['completed_epochs']


def command(wanted, folder):
    if folder and (folder / 'last.pt').is_file():
        return [PYTHON, '-u', str(ROOT / 'train.py'), '--resume', str(folder / 'last.pt')]
    args = [PYTHON, '-u', str(ROOT / 'train.py')]
    for key, value in wanted.items():
        args += [f'--{key.replace("_", "-")}', str(value)]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    for name, wanted in EXPERIMENTS:
        folder = find_run(wanted)
        done = progress(folder) if folder else 0
        state = f'{folder.name if folder else "not started"} ({done}/{wanted["epochs"]} epochs)'
        if args.list:
            print(f'{name}: {state}')
            continue
        if done >= wanted['epochs']:
            log(f'{name}: complete, skipping — {state}')
            continue
        if folder and not (folder / 'last.pt').is_file():
            log(f'{name}: {folder.name} has no last.pt (interrupted in epoch 1); starting a fresh run')
            folder = None
        cmd = command(wanted, folder)
        log(f'{name}: {"resuming" if folder else "starting"} — {state}: {" ".join(cmd[2:])}')
        with (ROOT / 'artifacts' / f'train-{name}.log').open('a', encoding='utf-8') as out:
            code = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT.parent)
        log(f'{name}: train.py exited with code {code}')
        if code != 0:
            log('Stopping the queue; inspect the run log before re-running.')
            sys.exit(code)
    if not args.list:
        log('Queue finished.')


if __name__ == '__main__':
    main()
