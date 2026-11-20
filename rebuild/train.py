"""Local-only training; tiny-subset proof first, validation selects full checkpoints."""
import argparse
from contextlib import closing
import hashlib
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.transforms import functional as TF

from audit_dataset import ROOT, DATA, rows, decode
from model import build_model, tensor_rgb, metrics, MEAN, STD, CORAL_IDS
from global_loader_prototype import GlobalTrainingCache

DEFAULT_GLOBAL_CACHE = ROOT / '.cache' / 'global-loader-prototype.sqlite3'


def training_rows(method, epoch, seed, cache_path, revision, count):
    if method == 'buffer':
        yield from shuffled_rows()
    elif method == 'global':
        with closing(GlobalTrainingCache(cache_path, revision, count)) as cache:
            yield from cache.rows(epoch, seed)
    else:
        raise ValueError(f'Unknown shuffle method: {method}')


def optimizer_step(model, optimizer, scaler, criterion, x, y, device):
    """Shared update used by training and the short integration check."""
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
        output = model(x)
        loss = criterion(output['out'], y) + 0.4 * criterion(output['aux'], y)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training loss; stopping without saving a new checkpoint')
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach())


def sample(row, crop, augment):
    image = decode(row['image']).convert('RGB')
    mask = decode(row['label'])
    if augment:
        scale = random.uniform(0.5, 1.0)
        size = (max(crop, round(image.width * scale)), max(crop, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.BILINEAR)
        mask = mask.resize(size, Image.Resampling.NEAREST)
        x, y = random.randint(0, image.width - crop), random.randint(0, image.height - crop)
    else:
        x, y = (image.width - crop) // 2, (image.height - crop) // 2
    box = (x, y, x + crop, y + crop)
    image, mask = image.crop(box), mask.crop(box)
    if augment and random.random() < 0.5:
        image, mask = TF.hflip(image), TF.hflip(mask)
    target = np.asarray(mask).astype(np.int64) - 1
    return tensor_rgb(image), torch.from_numpy(target)


def batches(source, size):
    iterator = iter(source)
    while batch := list(itertools.islice(iterator, size)):
        yield batch


def shuffled_rows(buffer_size=64):
    """Bounded-memory shuffle; never samples validation or test rows."""
    buffer = []
    for row in rows('train'):
        buffer.append(row)
        if len(buffer) >= buffer_size:
            yield buffer.pop(random.randrange(len(buffer)))
    random.shuffle(buffer)
    yield from buffer


def target_counts(target):
    """Count actual sampled target pixels; index 0 represents raw dataset ID 1."""
    return torch.bincount(target[target >= 0], minlength=39)


@torch.inference_mode()
def evaluate(model, device, source, crop=512, progress=False):
    model.eval()
    cm = torch.zeros((39, 39), dtype=torch.int64, device=device)
    for index, row in enumerate(source, start=1):
        image = decode(row['image']).convert('RGB')
        target = torch.from_numpy(np.asarray(decode(row['label'])).astype(np.int64) - 1).to(device)
        # Full-image evaluation at a bounded resolution, restored before scoring.
        image.thumbnail((1024, 512), Image.Resampling.BILINEAR)
        logits = model(tensor_rgb(image).unsqueeze(0).to(device))['out']
        prediction = torch.nn.functional.interpolate(logits, size=target.shape, mode='bilinear', align_corners=False).argmax(1)[0]
        valid = target >= 0
        cm += torch.bincount(39 * target[valid] + prediction[valid], minlength=39 * 39).reshape(39, 39)
        if progress and index % 25 == 0:
            print(f'validation images processed={index}', flush=True)
    return metrics(cm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tiny', action='store_true')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--crop', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffle', choices=['buffer', 'global'], default='buffer')
    parser.add_argument('--global-cache', default=str(DEFAULT_GLOBAL_CACHE), help='Verified training SQLite cache; used only with --shuffle global')
    args = parser.parse_args()
    if args.batch_size < 1 or args.crop < 32:
        parser.error('Batch size must be positive; crop must be at least 32')
    if args.epochs < 1 or args.steps < 1:
        parser.error('Epochs and steps must be positive')
    if args.tiny and args.shuffle != 'buffer':
        parser.error('Tiny mode uses fixed crops; --shuffle global applies to full training only')
    audit = json.loads((ROOT / 'audit-report.json').read_text())
    if not audit['passed_structural_checks']:
        raise RuntimeError('Dataset audit must pass first')
    if not args.tiny:
        gate = json.loads((ROOT / 'tiny-report.json').read_text())
        if not gate['passed']:
            raise RuntimeError('Tiny-subset learning must pass before full training')
    count = audit['splits']['train']['images']
    order_metadata = {'method': 'fixed_tiny' if args.tiny else args.shuffle,
                      'seed': args.seed, 'dataset_revision': audit['revision'],
                      'training_images': count, 'buffer_size': 64 if args.shuffle == 'buffer' else None,
                      'rng': 'independent Random(seed + zero_based_epoch)' if args.shuffle == 'global' else 'shared Python random with augmentations',
                      'augmentation_rng': 'Python random seeded once with run seed; crops are not assigned per image',
                      'cache_schema': 1 if args.shuffle == 'global' else None,
                      'cache_path': str(Path(args.global_cache).resolve()) if args.shuffle == 'global' else None}
    if args.shuffle == 'global':
        if not Path(args.global_cache).is_file():
            parser.error('Global cache missing. Prepare/verify it with rebuild/verify_global_loader.py first; no fallback to buffer.')
        with closing(GlobalTrainingCache(args.global_cache, audit['revision'], count)):
            pass
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.hub.set_dir(str(ROOT / '.cache' / 'torch'))
    model = build_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    folder = ROOT / 'artifacts' / ('tiny' if args.tiny else time.strftime('%Y%m%d-%H%M%S'))
    folder.mkdir(parents=True, exist_ok=True)
    print(f'Run directory: {folder.resolve()}', flush=True)
    print(f'Shuffle method: {order_metadata["method"]}', flush=True)
    (folder / 'run-config.json').write_text(json.dumps({'config': vars(args), 'data_order': order_metadata}, indent=2))
    tiny_rows = list(itertools.islice(rows('train'), 4)) if args.tiny else None
    fixed = [sample(row, args.crop, False) for row in tiny_rows] if args.tiny else None
    best, history = -1, []
    started = time.perf_counter()
    for epoch in range(1 if args.tiny else args.epochs):
        epoch_started = time.perf_counter()
        sampled_counts = torch.zeros(39, dtype=torch.int64, device=device)
        model.train()
        # Freeze BN statistics: the global pooling branch otherwise fails with batch size 1.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        losses = []
        amp_skipped_updates = 0
        order_sha = None
        if args.shuffle == 'global':
            with closing(GlobalTrainingCache(args.global_cache, audit['revision'], count)) as cache:
                order_ids = cache.order(epoch, args.seed)
                index = cache.connection.execute('SELECT id,image_name,mask_name FROM samples ORDER BY id').fetchall()
            order_text = json.dumps({'epoch': epoch + 1, 'seed': args.seed, 'dataset_revision': audit['revision'],
                                     'order_ids': order_ids, 'index': index}, indent=2)
            (folder / f'order-epoch-{epoch + 1:03d}.json').write_bytes(order_text.encode())
            order_sha = hashlib.sha256(order_text.encode()).hexdigest()
        source = ([random.choice(fixed) for _ in range(args.steps * args.batch_size)] if args.tiny else
                  (sample(row, args.crop, True) for row in training_rows(args.shuffle, epoch, args.seed, args.global_cache, audit['revision'], count)))
        for step, batch in enumerate(batches(source, args.batch_size)):
            x = torch.stack([item[0] for item in batch]).to(device)
            y = torch.stack([item[1] for item in batch]).to(device)
            if not (y >= 0).any():
                continue
            sampled_counts += target_counts(y)
            scale_before = scaler.get_scale()
            losses.append(optimizer_step(model, optimizer, scaler, criterion, x, y, device))
            amp_skipped_updates += int(scaler.get_scale() < scale_before)
            if step % 25 == 0:
                print(f'epoch={epoch + 1} step={step} loss={losses[-1]:.4f}', flush=True)
        if not losses or amp_skipped_updates == len(losses):
            raise RuntimeError('Epoch made no optimizer updates; investigate masks or AMP before proceeding')
        if args.tiny:
            model.eval()
            cm = torch.zeros((39, 39), dtype=torch.int64, device=device)
            with torch.inference_mode():
                for x, y in fixed:
                    y = y.to(device)
                    pred = model(x[None].to(device))['out'].argmax(1)[0]
                    valid = y >= 0
                    cm += torch.bincount(39 * y[valid] + pred[valid], minlength=1521).reshape(39, 39)
            result = metrics(cm)
        else:
            print(f'epoch={epoch + 1} training complete; starting validation', flush=True)
            result = evaluate(model, device, rows('validation'), progress=True)
        record = {'epoch': epoch + 1, 'mean_loss': float(np.mean(losses)), **result}
        record['order_sha256'] = order_sha
        record['amp_skipped_updates'] = amp_skipped_updates
        record['optimizer_updates'] = len(losses) - amp_skipped_updates
        counts = sampled_counts.cpu()
        total = int(counts.sum())
        record['sampled_train_pixel_counts_raw_ids_1_to_39'] = counts.tolist()
        record['sampled_train_coral_fraction'] = float(counts[[i - 1 for i in CORAL_IDS]].sum()) / total if total else None
        record['epoch_seconds'] = time.perf_counter() - epoch_started
        record['elapsed_seconds'] = time.perf_counter() - started
        record['peak_gpu_mb'] = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == 'cuda' else None
        history.append(record)
        metadata = {'architecture': 'deeplabv3_mobilenet_v3_large', 'num_classes': 39,
                    'dataset_revision': audit['revision'], 'raw_ids': list(range(1, 40)),
                    'id2label': json.loads((DATA / 'id2label.json').read_text()),
                    'mean': MEAN, 'std': STD, 'inference_max_size': [1024, 512],
                    'config': vars(args), 'torch_version': str(torch.__version__),
                    'data_order': order_metadata, 'order_sha256': order_sha,
                    'evaluation': result, 'model_version': folder.name, 'release_approved': False}
        if result['mean_iou'] > best:
            best = result['mean_iou']
            torch.save({'state_dict': model.cpu().state_dict(), 'metadata': metadata}, folder / 'best.pt')
            model.to(device)
        (folder / 'history.json').write_text(json.dumps(history, indent=2))
        print(f'epoch={epoch + 1} mean_iou={result["mean_iou"]:.4f} '
              f'coral_precision={result["coral_precision"]} coral_recall={result["coral_recall"]} '
              f'train_coral_fraction={record["sampled_train_coral_fraction"]} '
              f'amp_skipped_updates={amp_skipped_updates} '
              f'epoch_seconds={record["epoch_seconds"]:.1f}', flush=True)
    if args.tiny:
        report = {'passed': bool(result['mean_iou'] >= 0.5 and np.mean(losses[-10:]) < np.mean(losses[:10])),
                  'scope': 'Four fixed training crops only; not a generalization score',
                  'first_10_loss': float(np.mean(losses[:10])), 'last_10_loss': float(np.mean(losses[-10:])),
                  'metrics': result, 'seconds': time.perf_counter() - started,
                  'peak_gpu_mb': torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == 'cuda' else None}
        (ROOT / 'tiny-report.json').write_text(json.dumps(report, indent=2))
        if not report['passed']:
            raise SystemExit('Tiny learning gate failed; inspect before full training')


if __name__ == '__main__':
    main()
