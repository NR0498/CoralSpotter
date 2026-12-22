"""Export training runs as compact, versioned JSON for the dashboard. Read-only on artifacts.

Layout of --output (contract documented in DASHBOARD_DATA.md):
  manifest.json  labels.json  runs.json  runs/<run_id>.json  examples/<run_id>/*
Validation metrics only: test-split scores are never produced or read here.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from audit_dataset import ROOT, DATA
from model import CORAL_IDS

SCHEMA_VERSION = 1
CURVE_KEYS = ['mean_loss', 'mean_iou', 'coral_precision', 'coral_recall', 'epoch_seconds',
              'amp_skipped_updates', 'sampled_train_coral_fraction', 'peak_gpu_mb',
              'learning_rate_end']
LIMITATIONS = [
    'Run comparisons use the official validation split; only the promoted production model has a test score, evaluated once.',
    'The official test split contains one exact duplicate pair (test:254, test:256).',
    'Grouped coral precision/recall does not require the correct coral subtype.',
    'Performance on photographs unlike Coralscapes has not been measured.',
]


def labels():
    id2label = json.loads((DATA / 'id2label.json').read_text())
    colors = json.loads((DATA / 'label2color.json').read_text())
    return [{'id': raw_id, 'name': id2label[str(raw_id)], 'color': colors[id2label[str(raw_id)]],
             'is_coral': raw_id in CORAL_IDS} for raw_id in range(1, 40)]


def class_stats(confusion):
    """Rows are annotated classes, columns predicted, index i = raw ID i + 1."""
    cm = np.asarray(confusion, dtype=np.float64)
    tp, actual, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    union = actual + predicted - tp
    ratio = lambda a, b: [float(x / y) if y else None for x, y in zip(a, b)]
    return {'pixel_accuracy': float(tp.sum() / cm.sum()) if cm.sum() else None,
            'iou': ratio(tp, union), 'precision': ratio(tp, predicted), 'recall': ratio(tp, actual),
            'annotated_pixels': actual.astype(int).tolist(), 'predicted_pixels': predicted.astype(int).tolist()}


def best_index(history):
    """Same rule as train.py: first epoch with the strictly highest mean IoU."""
    best, index = -1, None
    for i, record in enumerate(history):
        if record['mean_iou'] is not None and record['mean_iou'] > best:
            best, index = record['mean_iou'], i
    return index


def checkpoint_metadata(path):
    if not path.is_file():
        return None
    return torch.load(path, map_location='cpu', weights_only=True)['metadata']


def export_run(folder, output):
    history = json.loads((folder / 'history.json').read_text())
    metadata = checkpoint_metadata(folder / 'best.pt')
    run_config = json.loads((folder / 'run-config.json').read_text()) if (folder / 'run-config.json').is_file() else None
    config = (run_config or {}).get('config') or (metadata or {}).get('config') or {}
    if config.get('tiny') or folder.name == 'tiny':
        return None
    index = best_index(history)
    best = history[index]
    stats = class_stats(best['confusion_matrix'])
    names = [label['name'] for label in labels()]
    if metadata and abs(metadata['evaluation']['mean_iou'] - best['mean_iou']) > 1e-9:
        raise ValueError(f'{folder.name}: best.pt metrics do not match history epoch {best["epoch"]}')
    shuffle = config.get('shuffle', 'buffer')
    summary = {'run_id': folder.name, 'started': time.strftime('%Y-%m-%dT%H:%M:%S', time.strptime(folder.name, '%Y%m%d-%H%M%S')),
               'epochs': len(history), 'best_epoch': best['epoch'], 'shuffle': shuffle,
               'architecture': (metadata or {}).get('architecture'),
               'config': {k: config.get(k) for k in ('epochs', 'batch_size', 'crop', 'seed')}
                         | {'shuffle': shuffle, 'lr': config.get('lr', 0.0003),
                            'lr_schedule': config.get('lr_schedule', 'constant'), 'warmup_steps': config.get('warmup_steps', 0),
                            'class_weights': config.get('class_weights', 'none'),
                            'class_weight_max': config.get('class_weight_max') if config.get('class_weights', 'none') != 'none' else None},
               'best': {'mean_iou': best['mean_iou'], 'coral_precision': best['coral_precision'],
                        'coral_recall': best['coral_recall'], 'pixel_accuracy': stats['pixel_accuracy'],
                        'positive_iou_classes': sum(1 for v in stats['iou'] if v)},
               'total_seconds': history[-1].get('elapsed_seconds'),
               'has_checkpoint': metadata is not None,
               'release_approved': bool((metadata or {}).get('release_approved')),
               'has_examples': (folder / 'prediction-review' / 'summary.json').is_file(),
               'complete': len(history) >= int(config.get('epochs') or len(history))}
    detail = {'schema_version': SCHEMA_VERSION, **summary,
              'curves': [{'epoch': r['epoch'], **{k: r.get(k) for k in CURVE_KEYS}} for r in history],
              'best_classes': [{'id': i + 1, 'name': names[i], 'is_coral': i + 1 in CORAL_IDS,
                                'iou': stats['iou'][i], 'precision': stats['precision'][i], 'recall': stats['recall'][i],
                                'annotated_pixels': stats['annotated_pixels'][i],
                                'predicted_pixels': stats['predicted_pixels'][i]} for i in range(39)],
              'best_confusion_matrix': {'rows': 'annotated raw IDs 1-39', 'columns': 'predicted raw IDs 1-39',
                                        'counts': best['confusion_matrix']}}
    (output / 'runs').mkdir(parents=True, exist_ok=True)
    (output / 'runs' / f'{folder.name}.json').write_text(json.dumps(detail))
    if summary['has_examples']:
        target = output / 'examples' / folder.name
        target.mkdir(parents=True, exist_ok=True)
        for name in ('summary.json', 'train.jpg', 'validation.jpg'):
            if (folder / 'prediction-review' / name).is_file():
                shutil.copy2(folder / 'prediction-review' / name, target / name)
    return summary


def export(artifacts, output):
    output.mkdir(parents=True, exist_ok=True)
    runs = []
    for folder in sorted(artifacts.iterdir()):
        if (folder / 'history.json').is_file():
            try:
                time.strptime(folder.name, '%Y%m%d-%H%M%S')
            except ValueError:
                continue  # tiny/diagnostic folders are not training runs
            if (summary := export_run(folder, output)):
                runs.append(summary)
    candidates = [run for run in runs if run['has_checkpoint']]
    candidate = max(candidates, key=lambda run: run['best']['mean_iou'])['run_id'] if candidates else None
    (output / 'labels.json').write_text(json.dumps(labels(), indent=2))
    (output / 'runs.json').write_text(json.dumps({'schema_version': SCHEMA_VERSION, 'candidate_run': candidate,
                                                  'runs': runs}, indent=2))
    audit = json.loads((ROOT / 'audit-report.json').read_text()) if (ROOT / 'audit-report.json').is_file() else {}
    manifest = {'schema_version': SCHEMA_VERSION, 'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                'dataset': {'name': 'Coralscapes', 'revision': audit.get('revision'),
                            'splits': {k: v.get('images') for k, v in audit.get('splits', {}).items()},
                            'citation': 'Sauder et al., The Coralscapes Dataset (2025), https://arxiv.org/abs/2503.20000'},
                'candidate_run': candidate, 'run_count': len(runs), 'limitations': LIMITATIONS,
                'files': ['labels.json', 'runs.json'] + [f'runs/{r["run_id"]}.json' for r in runs]}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--output', type=Path, default=ROOT / 'dashboard-data')
    args = parser.parse_args()
    manifest = export(args.artifacts, args.output)
    print(f'Exported {manifest["run_count"]} runs (candidate {manifest["candidate_run"]}) to {args.output.resolve()}')


if __name__ == '__main__':
    main()
