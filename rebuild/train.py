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
from model import build_model, tensor_rgb, metrics, segment_logits, MEAN, STD, CORAL_IDS
from global_loader_prototype import GlobalTrainingCache

DEFAULT_GLOBAL_CACHE = ROOT / '.cache' / 'global-loader-prototype.sqlite3'
SMOKE_TRAIN_IMAGES = 8
SMOKE_VALIDATION_IMAGES = 4


def training_rows(method, epoch, seed, cache_path, revision, count):
    if method == 'buffer':
        yield from shuffled_rows()
    elif method == 'global':
        with closing(GlobalTrainingCache(cache_path, revision, count)) as cache:
            yield from cache.rows(epoch, seed)
    else:
        raise ValueError(f'Unknown shuffle method: {method}')


def load_extra_training(directories):
    """Rows and provenance from contributions.py exports; refuses exports without the duplicate check."""
    import pyarrow.parquet as pq
    rows_out, provenance = [], []
    for directory in directories or []:
        directory = Path(directory)
        manifest_path = directory / 'manifest.json'
        if not manifest_path.is_file():
            raise ValueError(f'{directory}: missing manifest.json; create it with contributions.py export')
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if 'dataset_duplicate_check' not in manifest or not manifest.get('label_source'):
            raise ValueError(f'{directory}: export lacks the Coralscapes duplicate check or label source; re-export it')
        shards = sorted((directory / 'data').glob('*.parquet'))
        items = [{'image': row['image'], 'label': row['label']}
                 for shard in shards for row in pq.read_table(shard, columns=['image', 'label']).to_pylist()]
        if len(items) != manifest['items']:
            raise ValueError(f'{directory}: {len(items)} rows but manifest lists {manifest["items"]}')
        rows_out += items
        provenance.append({'directory': str(directory.resolve()), 'items': len(items),
                           'label_source': manifest['label_source'],
                           'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                           'shard_sha256': [hashlib.sha256(shard.read_bytes()).hexdigest() for shard in shards]})
    return rows_out, provenance


def mix_extra(base, base_count, extra, epoch, seed):
    """Stream base rows with extra rows inserted at seeded positions; base order is unchanged.

    Positions are drawn over base_count + len(extra) so the base stream is never materialised.
    Any extra rows left if the base stream ends early are yielded at the end.
    """
    if not extra:
        yield from base
        return
    rng = random.Random(seed * 1_000_003 + 7919 + epoch)
    shuffled = rng.sample(extra, len(extra))
    positions = set(rng.sample(range(base_count + len(shuffled)), len(shuffled)))
    extra_iter, base_iter = iter(shuffled), iter(base)
    position = 0
    while True:
        if position in positions:
            yield next(extra_iter)
        else:
            row = next(base_iter, None)
            if row is None:
                break
            yield row
        position += 1
    yield from extra_iter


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


def lr_factor(step, total_steps, warmup_steps, schedule):
    """Multiplier on the base LR for the given number of completed optimizer updates."""
    if schedule == 'constant':
        return 1.0
    if schedule != 'poly':
        raise ValueError(f'Unknown LR schedule: {schedule}')
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return max(0.0, 1.0 - progress) ** 0.9


def class_weights(pixel_counts_raw_0_to_39, scheme, max_weight):
    """Per-output-channel CE weights from training-split pixel counts (raw ID 0 excluded).

    inv-sqrt: w_c proportional to 1/sqrt(f_c), normalised so the pixel-weighted mean is 1, then
    capped at max_weight (and re-normalised). Classes absent from training get the cap.
    """
    if scheme == 'none':
        return None
    if scheme != 'inv-sqrt':
        raise ValueError(f'Unknown class-weight scheme: {scheme}')
    counts = np.asarray(pixel_counts_raw_0_to_39[1:40], dtype=np.float64)
    if counts.shape != (39,) or counts.sum() <= 0:
        raise ValueError('Expected 40 raw-ID pixel counts with labelled training pixels')
    if max_weight < 1:
        raise ValueError('class weight cap must be at least 1')
    frequency = counts / counts.sum()
    raw = np.where(frequency > 0, 1 / np.sqrt(np.maximum(frequency, 1e-300)), np.inf)
    capped = lambda k: np.minimum(max_weight, k * raw)
    low, high = 0.0, 1.0
    while (frequency * capped(high)).sum() < 1:   # mean is monotone in k and reaches max_weight >= 1
        high *= 2
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if (frequency * capped(middle)).sum() < 1 else (low, middle)
    return [float(w) for w in capped(high)]


def rng_state():
    numpy_state = np.random.get_state()
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'numpy': [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]}


def restore_rng_state(state):
    python = state['python']
    random.setstate((python[0], tuple(python[1]), python[2]))
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    name, keys, *rest = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))


def atomic_save(obj, path):
    """Never leave a truncated checkpoint if training is interrupted mid-write."""
    temporary = path.with_name(path.name + '.partial')
    torch.save(obj, temporary)
    temporary.replace(path)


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
def evaluate(model, device, source, crop=512, progress=False, tta=False):
    model.eval()
    cm = torch.zeros((39, 39), dtype=torch.int64, device=device)
    for index, row in enumerate(source, start=1):
        image = decode(row['image']).convert('RGB')
        target = torch.from_numpy(np.asarray(decode(row['label'])).astype(np.int64) - 1).to(device)
        # Full-image evaluation at a bounded resolution, restored before scoring.
        image.thumbnail((1024, 512), Image.Resampling.BILINEAR)
        logits = segment_logits(model, tensor_rgb(image).unsqueeze(0).to(device), tta)
        prediction = torch.nn.functional.interpolate(logits, size=target.shape, mode='bilinear', align_corners=False).argmax(1)[0]
        valid = target >= 0
        cm += torch.bincount(39 * target[valid] + prediction[valid], minlength=39 * 39).reshape(39, 39)
        if progress and index % 25 == 0:
            print(f'validation images processed={index}', flush=True)
    return metrics(cm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tiny', action='store_true')
    parser.add_argument('--epochs', type=int, default=None, help='Default 20; with --resume, defaults to the saved value')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--crop', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffle', choices=['buffer', 'global'], default='buffer')
    parser.add_argument('--global-cache', default=str(DEFAULT_GLOBAL_CACHE), help='Verified training SQLite cache; used only with --shuffle global')
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--lr-schedule', choices=['constant', 'poly'], default='constant',
                        help='constant = historical behaviour; poly = (1 - progress)^0.9 decay per optimizer update')
    parser.add_argument('--warmup-steps', type=int, default=0, help='Linear warm-up updates (poly only)')
    parser.add_argument('--class-weights', choices=['none', 'inv-sqrt'], default='none',
                        help='none = historical unweighted CE; inv-sqrt = 1/sqrt(train pixel frequency), mean 1, capped')
    parser.add_argument('--class-weight-max', type=float, default=10.0)
    parser.add_argument('--smoke', action='store_true',
                        help='Pipeline check on 8 training / 4 validation images; checkpoints are never candidates')
    parser.add_argument('--extra-train', action='append', default=None, metavar='DIR',
                        help='contributions.py export to add to training only (repeatable); never used for validation/test')
    parser.add_argument('--resume', help='last.pt of an interrupted or shorter run; continues in its folder with its settings')
    args = parser.parse_args()
    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume, map_location='cpu', weights_only=True)
        saved = resume_state['config']
        requested_epochs = args.epochs
        for key, value in saved.items():
            if key not in ('epochs', 'resume'):
                setattr(args, key, value)
        args.epochs = saved['epochs'] if requested_epochs is None else requested_epochs
        if args.epochs != saved['epochs'] and args.lr_schedule != 'constant':
            parser.error('Changing --epochs on resume would alter a non-constant LR schedule; resume with the original epochs')
        if args.epochs <= resume_state['completed_epochs']:
            parser.error(f'Run already completed {resume_state["completed_epochs"]} epochs; pass a larger --epochs to extend it')
    elif args.epochs is None:
        args.epochs = 20
    if args.tiny and (args.resume or args.smoke):
        parser.error('Tiny mode is a fixed single-pass gate; it cannot be resumed or combined with --smoke')
    if args.lr <= 0 or args.warmup_steps < 0:
        parser.error('Learning rate must be positive and warm-up non-negative')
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
    if args.smoke and args.shuffle == 'global':
        parser.error('--smoke uses the buffer loader over the first training images; omit --shuffle global')
    order_metadata = {'method': 'fixed_tiny' if args.tiny else args.shuffle,
                      'seed': args.seed, 'dataset_revision': audit['revision'],
                      'training_images': count, 'buffer_size': 64 if args.shuffle == 'buffer' else None,
                      'rng': 'independent Random(seed + zero_based_epoch)' if args.shuffle == 'global' else 'shared Python random with augmentations',
                      'augmentation_rng': 'Python random seeded once with run seed; crops are not assigned per image',
                      'cache_schema': 1 if args.shuffle == 'global' else None,
                      'cache_path': str(Path(args.global_cache).resolve()) if args.shuffle == 'global' else None}
    if args.extra_train and (args.tiny or args.smoke):
        parser.error('--extra-train applies to full training runs only')
    extra_rows, extra_provenance = load_extra_training(args.extra_train)
    if extra_rows:
        order_metadata['extra_train'] = {'sources': extra_provenance, 'items': len(extra_rows),
                                         'mixing': 'inserted at Random(seed*1000003+7919+epoch) positions; base order unchanged'}
        print(f'Extra training rows: {len(extra_rows)} from {len(extra_provenance)} export(s) '
              f'({", ".join(sorted({p["label_source"] for p in extra_provenance}))})', flush=True)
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    weights = class_weights(audit['splits']['train'].get('pixel_counts_by_raw_id'), args.class_weights,
                            args.class_weight_max) if args.class_weights != 'none' else None
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device) if weights else None, ignore_index=-1)
    if weights:
        print(f'Class weights ({args.class_weights}, cap {args.class_weight_max}): '
              f'min {min(weights):.3f}, max {max(weights):.3f}', flush=True)
    train_images = min(count, SMOKE_TRAIN_IMAGES) if args.smoke else count + len(extra_rows)
    steps_per_epoch = args.steps if args.tiny else -(-train_images // args.batch_size)
    total_steps = steps_per_epoch * (1 if args.tiny else args.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total_steps, args.warmup_steps, args.lr_schedule))
    if args.resume:
        folder = Path(args.resume).resolve().parent
    else:
        stamp = time.strftime('%Y%m%d-%H%M%S')
        folder = ROOT / 'artifacts' / ('tiny' if args.tiny else f'smoke-{stamp}' if args.smoke else stamp)
    folder.mkdir(parents=True, exist_ok=True)
    print(f'Run directory: {folder.resolve()}', flush=True)
    print(f'Shuffle method: {order_metadata["method"]}; LR schedule: {args.lr_schedule} '
          f'(base {args.lr}, warm-up {args.warmup_steps}, {total_steps} planned updates)', flush=True)
    config_record = vars(args) | {'resume': None}
    loss_metadata = {'type': 'cross_entropy', 'aux_weight': 0.4, 'class_weights': args.class_weights,
                     'class_weight_max': args.class_weight_max if weights else None,
                     'weights_by_raw_id_1_to_39': weights,
                     'weight_source': 'audit-report.json train pixel_counts_by_raw_id' if weights else None}
    if resume_state and resume_state['metadata'].get('loss', {}).get('weights_by_raw_id_1_to_39') != weights:
        raise RuntimeError('Class weights differ from the interrupted run; refusing to resume')
    best, history, start_epoch, elapsed_before = -1, [], 0, 0.0
    if resume_state:
        if resume_state['data_order'] != order_metadata:
            raise RuntimeError('Saved data-order provenance differs from this environment; refusing to resume')
        model.load_state_dict(resume_state['model'])
        optimizer.load_state_dict(resume_state['optimizer'])
        scaler.load_state_dict(resume_state['scaler'])
        scheduler.load_state_dict(resume_state['scheduler'])
        # A longer constant-LR run keeps the same (constant) multiplier; re-plan the step total.
        best, history = resume_state['best_mean_iou'], resume_state['history']
        start_epoch, elapsed_before = resume_state['completed_epochs'], history[-1]['elapsed_seconds']
        restore_rng_state(resume_state['rng'])
        run_record = json.loads((folder / 'run-config.json').read_text())
        run_record['config']['epochs'] = args.epochs
        run_record.setdefault('resumes', []).append({'from_epoch': start_epoch, 'target_epochs': args.epochs,
                                                     'at': time.strftime('%Y-%m-%dT%H:%M:%S')})
        (folder / 'run-config.json').write_text(json.dumps(run_record, indent=2))
        print(f'Resumed after epoch {start_epoch}; best mean IoU so far {best:.4f}', flush=True)
    else:
        (folder / 'run-config.json').write_text(json.dumps({'config': config_record, 'data_order': order_metadata, 'loss': loss_metadata}, indent=2))
    tiny_rows = list(itertools.islice(rows('train'), 4)) if args.tiny else None
    fixed = [sample(row, args.crop, False) for row in tiny_rows] if args.tiny else None
    smoke_rows = list(itertools.islice(rows('train'), SMOKE_TRAIN_IMAGES)) if args.smoke else None
    started = time.perf_counter() - elapsed_before
    for epoch in range(start_epoch, 1 if args.tiny else args.epochs):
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
        if args.tiny:
            source = [random.choice(fixed) for _ in range(args.steps * args.batch_size)]
        elif args.smoke:
            source = (sample(row, args.crop, True) for row in random.sample(smoke_rows, len(smoke_rows)))
        else:
            base = training_rows(args.shuffle, epoch, args.seed, args.global_cache, audit['revision'], count)
            source = (sample(row, args.crop, True) for row in mix_extra(base, count, extra_rows, epoch, args.seed))
        for step, batch in enumerate(batches(source, args.batch_size)):
            x = torch.stack([item[0] for item in batch]).to(device)
            y = torch.stack([item[1] for item in batch]).to(device)
            if not (y >= 0).any():
                continue
            sampled_counts += target_counts(y)
            scale_before = scaler.get_scale()
            losses.append(optimizer_step(model, optimizer, scaler, criterion, x, y, device))
            if scaler.get_scale() < scale_before:
                amp_skipped_updates += 1   # optimizer did not step; do not advance the LR schedule
            else:
                scheduler.step()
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
            validation = itertools.islice(rows('validation'), SMOKE_VALIDATION_IMAGES) if args.smoke else rows('validation')
            result = evaluate(model, device, validation, progress=True)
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
        record['learning_rate_end'] = optimizer.param_groups[0]['lr']
        history.append(record)
        metadata = {'architecture': 'deeplabv3_mobilenet_v3_large', 'num_classes': 39,
                    'dataset_revision': audit['revision'], 'raw_ids': list(range(1, 40)),
                    'id2label': json.loads((DATA / 'id2label.json').read_text()),
                    'mean': MEAN, 'std': STD, 'inference_max_size': [1024, 512],
                    'config': config_record, 'loss': loss_metadata, 'torch_version': str(torch.__version__),
                    'data_order': order_metadata, 'order_sha256': order_sha,
                    'evaluation': result, 'model_version': folder.name, 'release_approved': False}
        cpu_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if result['mean_iou'] > best:
            best = result['mean_iou']
            atomic_save({'state_dict': cpu_state, 'metadata': metadata}, folder / 'best.pt')
        (folder / 'history.json').write_text(json.dumps(history, indent=2))
        if not args.tiny:
            # Exact continuation state (F09). Also preserves the final epoch when it is not the best.
            atomic_save({'model': cpu_state, 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                         'scheduler': scheduler.state_dict(), 'rng': rng_state(), 'completed_epochs': epoch + 1,
                         'best_mean_iou': best, 'history': history, 'config': config_record,
                         'data_order': order_metadata, 'metadata': metadata | {'evaluation': result}},
                        folder / 'last.pt')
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
