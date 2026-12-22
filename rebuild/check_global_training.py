"""Two disposable GPU updates through the same loader/update code as training."""
from contextlib import closing
from datetime import datetime
import io
import itertools
import json
import random
import time

import numpy as np
import torch
from torch import nn

from audit_dataset import ROOT
from model import build_model
from train import DEFAULT_GLOBAL_CACHE, training_rows, sample, optimizer_step


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('GPU integration check requires CUDA')
    audit = json.loads((ROOT / 'audit-report.json').read_text())
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.hub.set_dir(str(ROOT / '.cache' / 'torch'))
    device = torch.device('cuda')
    model = build_model(pretrained=True).to(device).train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda')
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    with closing(training_rows('global', 0, 42, DEFAULT_GLOBAL_CACHE, audit['revision'], audit['splits']['train']['images'])) as source:
        examples = list(itertools.islice(source, 3))
    samples = [sample(row, 512, True) for row in examples]
    started = time.perf_counter()
    losses = []
    for selected in (samples[:2], samples[2:]):
        x = torch.stack([item[0] for item in selected]).to(device)
        y = torch.stack([item[1] for item in selected]).to(device)
        assert (y >= 0).any()
        skipped = 0
        for attempt in range(8):
            before = model.classifier[-1].weight.detach().clone()
            scale_before = scaler.get_scale()
            loss = optimizer_step(model, optimizer, scaler, criterion, x, y, device)
            assert all(torch.isfinite(p).all() for p in model.parameters())
            finite_gradients = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            changed = not torch.equal(before, model.classifier[-1].weight)
            if finite_gradients and changed:
                break
            # AMP may skip early updates while calibrating its initial scale.
            assert not changed and scaler.get_scale() < scale_before
            skipped += 1
            print(f'AMP safely skipped overflow update; scale {scale_before} -> {scaler.get_scale()}', flush=True)
        else:
            raise AssertionError('AMP did not recover to a finite optimizer update')
        losses.append({'batch_size': len(selected), 'loss': loss, 'finite_gradients': True,
                       'parameters_updated': True, 'amp_skipped_attempts': skipped, 'final_amp_scale': scaler.get_scale()})
        print(f'GPU integration update passed: batch={len(selected)}, loss={loss:.4f}', flush=True)
    model.eval()
    with torch.inference_mode():
        result = model(x)['out']
        assert result.shape == (1, 39, 512, 512) and torch.isfinite(result).all()
    # Check state compatibility without leaving a smoke checkpoint mistaken for a trained candidate.
    stream = io.BytesIO()
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'metadata': {'data_order': {'method': 'global', 'seed': 42, 'dataset_revision': audit['revision']}}}, stream)
    stream.seek(0)
    restored = torch.load(stream, map_location='cpu', weights_only=True)
    restored_model = build_model().eval()
    restored_model.load_state_dict(restored['state_dict'])
    assert restored['metadata']['data_order']['method'] == 'global'
    report = {'passed': True, 'scope': 'Two disposable integration updates; not accuracy evidence or full training',
              'source_files': [row['image']['path'] for row in examples], 'updates': losses,
              'eval_output_shape': list(result.shape), 'checkpoint_state_reload_passed': True,
              'dataset_revision': audit['revision'], 'seconds': time.perf_counter() - started,
              'peak_gpu_mib': torch.cuda.max_memory_allocated() / 1024 ** 2}
    folder = ROOT / 'artifacts' / ('global-training-check-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print(f'Saved {folder / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
