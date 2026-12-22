"""Audit raw/buffer/global orders without training or changing the training loader."""
import hashlib
import io
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
from PIL import Image

import train
from audit_dataset import ROOT, DATA


def consume_augmentation_rng(size, crop=512):
    """Replay exactly the Python RNG calls made by train.sample(augment=True)."""
    width, height = size
    scale = random.uniform(0.5, 1.0)
    width, height = max(crop, round(width * scale)), max(crop, round(height * scale))
    random.randint(0, width - crop)
    random.randint(0, height - crop)
    random.random()


def measure(order):
    sites = [row['site'] for row in order]
    runs = []
    for site in sites:
        if runs and runs[-1][0] == site:
            runs[-1][1] += 1
        else:
            runs.append([site, 1])
    result = {
        'images': len(order), 'unique_ids': len({r['id'] for r in order}),
        'sites': len(set(sites)),
        'adjacent_same_site_fraction': sum(a == b for a, b in zip(sites, sites[1:])) / (len(sites) - 1),
        'longest_same_site_run': max(n for _, n in runs),
        'same_site_batch_fraction': sum(sites[i] == sites[i + 1] for i in range(0, len(sites) - 1, 2)) / (len(sites) // 2),
        'windows': {}, 'last_128_site_counts': dict(Counter(sites[-128:])),
    }
    for window in (32, 64, 128):
        chunks = [sites[i:i + window] for i in range(0, len(sites) - window + 1, window)]
        result['windows'][str(window)] = {
            'definition': 'Non-overlapping full windows; incomplete final window excluded',
            'mean_unique_sites': statistics.mean(len(set(chunk)) for chunk in chunks),
            'min_unique_sites': min(len(set(chunk)) for chunk in chunks),
            'mean_dominant_site_fraction': statistics.mean(max(Counter(chunk).values()) / window for chunk in chunks),
        }
    return result


def replay_buffer(records, epochs=10, seed=42):
    previous = random.getstate()
    random.seed(seed)
    orders = []
    try:
        # Execute the actual buffer implementation, substituting only decoded image metadata.
        with patch.object(train, 'rows', lambda split: iter(records) if split == 'train' else iter(())):
            for _ in range(epochs):
                order = []
                for row in train.shuffled_rows():
                    order.append(row)
                    consume_augmentation_rng(row['size'])
                orders.append(order)
    finally:
        random.setstate(previous)
    return orders


def main():
    records = []
    for shard in sorted((DATA / 'data').glob('train-*.parquet')):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=['image']):
            for row in batch.to_pylist():
                filename = row['image']['path']
                with Image.open(io.BytesIO(row['image']['bytes'])) as image:
                    size = image.size  # Parse headers only; do not decode pixels.
                records.append({'id': len(records), 'filename': filename,
                                'site': re.match(r'(site\d+)_', Path(filename).name)[1], 'size': size})
        print(f'Indexed headers: {shard.name}; total={len(records)}', flush=True)
    audit = json.loads((ROOT / 'audit-report.json').read_text())
    assert len(records) == audit['splits']['train']['images'] == 1517
    assert len({r['filename'] for r in records}) == len(records)
    train_sites = {r['site'] for r in records}
    assert train_sites == set(audit['splits']['train']['sites'])
    assert not train_sites.intersection(audit['splits']['validation']['sites'] + audit['splits']['test']['sites'])
    modes = {'raw': [records] * 10, 'buffer64': replay_buffer(records)}
    modes['global'] = []
    for epoch in range(10):
        order = records.copy()
        random.Random(42 + epoch).shuffle(order)
        modes['global'].append(order)
    report = {'seed': 42, 'epochs': 10, 'batch_size': 2, 'crop': 512,
              'dataset_revision': audit['revision'], 'python': sys.version,
              'train_source_sha256': hashlib.sha256((ROOT / 'train.py').read_bytes()).hexdigest(),
              'method': 'Buffer orders replay actual shuffled_rows with the exact Python augmentation RNG draw sequence; global orders use independent Random(42 + epoch_index).',
              'limitations': ['Historical orders were not logged; buffer orders are reconstructed from current code and recorded seed, not a captured historical trace.',
                              'No image pixels, weights, gradients, or class balances are changed. Site mixing does not measure model accuracy.',
                              'The global proposal audits permutations, not the I/O performance of a future indexed loader.'],
              'training_index': records, 'results': {}}
    expected = set(range(len(records)))
    for mode, orders in modes.items():
        report['results'][mode] = []
        for epoch, order in enumerate(orders, 1):
            ids = [r['id'] for r in order]
            assert len(ids) == len(expected) and set(ids) == expected
            result = {'epoch': epoch, 'coverage_passed': True, 'order_ids': ids, **measure(order)}
            report['results'][mode].append(result)
        metrics = report['results'][mode]
        print(mode, 'adjacent_same_site=', statistics.mean(m['adjacent_same_site_fraction'] for m in metrics),
              'longest_run_range=', (min(m['longest_same_site_run'] for m in metrics), max(m['longest_same_site_run'] for m in metrics)),
              '64_window_sites=', statistics.mean(m['windows']['64']['mean_unique_sites'] for m in metrics), flush=True)
    output = ROOT / 'artifacts' / 'ordering-audit'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    print(f'Saved {output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
