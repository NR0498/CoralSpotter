"""Explicit post-training evaluation. Never selects checkpoints using test scores."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from audit_dataset import rows
from model import build_model
from train import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = checkpoint['metadata']['config']
    if config.get('tiny') or config.get('smoke'):
        raise ValueError('Tiny-overfit and smoke checkpoints are not generalization candidates')
    model = build_model().to(args.device)
    model.load_state_dict(checkpoint['state_dict'])
    started = time.perf_counter()
    result = evaluate(model, args.device, rows(args.split))
    result.update({'split': args.split, 'device': args.device,
                   'elapsed_seconds': time.perf_counter() - started,
                   'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   'metadata': checkpoint['metadata'],
                   'limitation': 'Official test includes a duplicate image pair; unfamiliar images require separate review.'})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
