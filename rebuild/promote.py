"""Select the best trained model, evaluate it once on test, and publish it as the production bundle.

  python rebuild/promote.py [--top 3] [--device cuda] [--dry-run]

1. Refresh the dashboard export and shortlist the top runs by validation mean IoU.
2. Score each shortlisted checkpoint on validation with and without horizontal-flip TTA
   (no-TTA scores come from the run history; TTA scores are computed and cached).
3. Choose the best (run, tta) by validation mean IoU. Test data never influences this choice.
4. Evaluate the choice on the official test split once; results are cached per checkpoint
   hash and TTA flag, so re-running promote never re-scores test for the same model.
5. Check release-criteria.json, export a verified ONNX bundle to production/model, and write
   production/production.json (+ an append-only production/history.jsonl).
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

from audit_dataset import ROOT, rows
from export_dashboard_data import class_stats, export as export_dashboard
from model import build_model
from train import evaluate

PRODUCTION = ROOT / 'production'
CRITERIA = ROOT / 'release-criteria.json'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarise(result):
    stats = class_stats(result['confusion_matrix'])
    return {'mean_iou': result['mean_iou'], 'coral_precision': result['coral_precision'],
            'coral_recall': result['coral_recall'], 'pixel_accuracy': stats['pixel_accuracy'],
            'positive_iou_classes': sum(1 for v in stats['iou'] if v), 'per_class_iou': stats['iou']}


class Cache:
    """JSON file of evaluation results keyed by '<split>:<checkpoint sha>:<tta>'."""

    def __init__(self, path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.is_file() else {}

    def get_or_compute(self, key, compute):
        if key not in self.data:
            self.data[key] = {**compute(), 'evaluated_at': time.strftime('%Y-%m-%dT%H:%M:%S')}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2))
        return self.data[key]


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = state['metadata']['config']
    if config.get('tiny') or config.get('smoke'):
        raise ValueError(f'{checkpoint} is not a generalisation candidate')
    model = build_model().to(device)
    model.load_state_dict(state['state_dict'])
    return model.eval(), state['metadata']


def check_criteria(criteria, validation, test, agreement, current):
    checks = [
        ('Validation mean IoU ≥ {:.0%}', criteria['min_validation_mean_iou'], validation['mean_iou'], lambda v, t: v >= t),
        ('Validation coral precision ≥ {:.0%}', criteria['min_validation_coral_precision'], validation['coral_precision'], lambda v, t: v >= t),
        ('Validation coral recall ≥ {:.0%}', criteria['min_validation_coral_recall'], validation['coral_recall'], lambda v, t: v >= t),
        ('Test mean IoU ≥ {:.0%}', criteria['min_test_mean_iou'], test['mean_iou'], lambda v, t: v >= t),
        # One-sided: only a test score *below* validation suggests overfitting to the validation split.
        ('Test mean IoU not more than {:.0%} below validation',
         criteria.get('max_test_shortfall_below_validation', criteria.get('max_validation_test_mean_iou_gap')),
         validation['mean_iou'] - test['mean_iou'], lambda v, t: v <= t),
        ('ONNX label agreement with PyTorch ≥ {:.1%}', criteria['min_onnx_label_agreement'], agreement, lambda v, t: v >= t),
    ]
    out = [{'description': text.format(threshold), 'threshold': threshold, 'value': value,
            'observed': f'{value:.2%}', 'passed': bool(value is not None and rule(value, threshold))}
           for text, threshold, value, rule in checks]
    shortfall = out[4]
    shortfall['observed'] = (f'test is {-shortfall["value"]:.2%} points above validation' if shortfall['value'] < 0
                             else f'test is {shortfall["value"]:.2%} points below validation')
    if criteria.get('must_not_regress_production') and current:
        previous = current['validation']['mean_iou']
        out.append({'description': f'Not worse than current production ({current["run_id"]}, {previous:.2%} validation mean IoU)',
                    'threshold': previous, 'value': validation['mean_iou'], 'observed': f'{validation["mean_iou"]:.2%}',
                    'passed': validation['mean_iou'] >= previous - 1e-12})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--top', type=int, default=3, help='Shortlist size by validation mean IoU')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no-tta', action='store_true', help='Only consider single-pass inference')
    parser.add_argument('--dry-run', action='store_true', help='Select and report; skip test evaluation and publishing')
    args = parser.parse_args()
    torch.set_num_threads(4)
    criteria = json.loads(CRITERIA.read_text())
    export_dashboard(ROOT / 'artifacts', ROOT / 'dashboard-data')
    runs = json.loads((ROOT / 'dashboard-data' / 'runs.json').read_text())['runs']
    shortlist = sorted((r for r in runs if r['has_checkpoint'] and r.get('complete', True)), key=lambda r: r['best']['mean_iou'], reverse=True)[:args.top]
    cache = Cache(PRODUCTION / 'evaluations.json')
    options = []
    for run in shortlist:
        checkpoint = ROOT / 'artifacts' / run['run_id'] / 'best.pt'
        digest = sha256(checkpoint)
        detail = json.loads((ROOT / 'dashboard-data' / 'runs' / f'{run["run_id"]}.json').read_text())
        plain = {**run['best'], 'per_class_iou': [c['iou'] for c in detail['best_classes']]}
        options.append({'run': run, 'checkpoint': checkpoint, 'sha256': digest, 'tta': False, 'validation': plain})
        if not args.no_tta:
            model, _ = load_model(checkpoint, args.device)
            print(f'Validating {run["run_id"]} with flip TTA…', flush=True)
            tta = cache.get_or_compute(f'validation:{digest}:tta', lambda: summarise(evaluate(model, args.device, rows('validation'), tta=True)))
            options.append({'run': run, 'checkpoint': checkpoint, 'sha256': digest, 'tta': True, 'validation': tta})
            del model
    for option in options:
        v = option['validation']
        print(f'{option["run"]["run_id"]} tta={option["tta"]!s:5} val mIoU={v["mean_iou"]:.4f} '
              f'coral P={v["coral_precision"]:.4f} R={v["coral_recall"]:.4f}', flush=True)
    choice = max(options, key=lambda o: o['validation']['mean_iou'])
    print(f'Selected {choice["run"]["run_id"]} (tta={choice["tta"]}) by validation mean IoU', flush=True)
    comparison = [{'run_id': o['run']['run_id'], 'tta': o['tta'], **{k: o['validation'][k] for k in
                   ('mean_iou', 'coral_precision', 'coral_recall', 'pixel_accuracy', 'positive_iou_classes')}} for o in options]
    if args.dry_run:
        print(json.dumps(comparison, indent=2))
        return
    model, metadata = load_model(choice['checkpoint'], args.device)
    test_key = f'test:{choice["sha256"]}:{"tta" if choice["tta"] else "plain"}'
    print('Evaluating the selected model on the test split (once per checkpoint/TTA)…', flush=True)
    test = cache.get_or_compute(test_key, lambda: summarise(evaluate(model, args.device, rows('test'), tta=choice['tta'])))
    del model

    from export_onnx import export as export_onnx, validation_images, verify
    staging = PRODUCTION / 'model.staging'
    shutil.rmtree(staging, ignore_errors=True)
    predictor, bundle = export_onnx(choice['checkpoint'], staging, tta=choice['tta'])
    verification = verify(predictor, staging, list(validation_images(5)))
    current_path = PRODUCTION / 'production.json'
    current = json.loads(current_path.read_text()) if current_path.is_file() else None
    if current and current.get('checkpoint_sha256') == choice['sha256'] and current.get('tta') == choice['tta']:
        current = None   # re-promoting the same model is not a regression check against itself
    checks = check_criteria(criteria, choice['validation'], test, verification['min_label_agreement_same_resolution'], current)
    approved = all(c['passed'] for c in checks)
    if current and not next(c for c in checks if c['description'].startswith('Not worse'))['passed']:
        shutil.rmtree(staging)
        raise SystemExit('Selected model is worse than the current production model; production left unchanged')
    # The bundle's own metadata carries the release decision, so every runtime (server, browser) shows it.
    bundle['model']['release_approved'] = approved
    bundle['model']['release_criteria'] = 'release-criteria.json'
    (staging / 'model.json').write_text(json.dumps(bundle, indent=2))
    target = PRODUCTION / 'model'
    shutil.rmtree(target, ignore_errors=True)
    if target.exists():
        raise SystemExit(f'{target} is in use (stop serve.py first); production left unchanged')
    staging.replace(target)
    record = {'schema_version': 1, 'promoted_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
              'run_id': choice['run']['run_id'], 'epoch': choice['run']['best_epoch'], 'tta': choice['tta'],
              'runtime': 'onnxruntime', 'bundle': 'model', 'checkpoint': str(choice['checkpoint'].relative_to(ROOT)),
              'checkpoint_sha256': choice['sha256'], 'onnx_sha256': bundle['model']['onnx_sha256'],
              'config': choice['run']['config'], 'validation': choice['validation'],
              'test': {**test, 'note': 'Official test split, evaluated once for this checkpoint/TTA; includes duplicate pair test:254/test:256.'},
              'onnx_verification': {k: v for k, v in verification.items() if k != 'images'},
              'criteria': checks, 'criteria_source': 'release-criteria.json', 'release_approved': approved,
              'compared': comparison, 'dataset_revision': metadata['dataset_revision'],
              'note': 'Selected on validation only. Release criteria are a local showcase gate, not field validation.'}
    current_path.write_text(json.dumps(record, indent=2))
    with (PRODUCTION / 'history.jsonl').open('a') as log:
        log.write(json.dumps({k: record[k] for k in ('promoted_at', 'run_id', 'epoch', 'tta', 'checkpoint_sha256', 'release_approved')}
                             | {'validation_mean_iou': choice['validation']['mean_iou'], 'test_mean_iou': test['mean_iou']}) + '\n')
    for check in checks:
        print(f'{"PASS" if check["passed"] else "FAIL"}  {check["description"]}: {check["observed"]}')
    print(f'Production model: {record["run_id"]} epoch {record["epoch"]} tta={record["tta"]} '
          f'val mIoU {choice["validation"]["mean_iou"]:.4f} test mIoU {test["mean_iou"]:.4f} approved={approved}')


if __name__ == '__main__':
    main()
