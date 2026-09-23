"""Audit the pinned original Parquet splits without extracting another dataset copy."""
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'coralscapes'


def decode(cell):
    if not cell.get('bytes'):
        raise ValueError('Expected embedded image bytes in the core dataset')
    with Image.open(io.BytesIO(cell['bytes'])) as image:
        image.load()
        return image.copy()


def rows(split):
    for shard in sorted((DATA / 'data').glob(f'{split}-*.parquet')):
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=8):
            yield from batch.to_pylist()


def inspect_pair(image, mask):
    labels = np.asarray(mask)
    errors = []
    if image.size != mask.size:
        errors.append('image_mask_size_mismatch')
    if labels.ndim != 2:
        errors.append('mask_not_single_channel')
    elif not np.isin(labels, np.arange(40)).all():
        errors.append('labels_outside_0_to_39')
    counts = np.bincount(labels.ravel(), minlength=40).tolist() if not errors else None
    return errors, counts


def main():
    manifest = json.loads((ROOT / 'download-manifest.json').read_text())
    report = {'revision': manifest['revision'], 'splits': {}, 'errors': [],
              'exact_duplicate_pairs': [], 'cross_split_duplicates': [],
              'zero_label_policy': '0 is ignored; model classes are dataset IDs 1–39',
              'limitations': ['Exact decoded-pixel hashing does not detect near duplicates.',
                             'Matching dimensions do not prove semantic annotation alignment; inspect notebook.']}
    seen = {}
    site_splits = {}
    for split, expected in manifest['official_counts'].items():
        count = 0
        frequencies = np.zeros(40, dtype=np.int64)
        sites = set()
        for index, row in enumerate(rows(split)):
            image, mask = decode(row['image']).convert('RGB'), decode(row['label'])
            errors, counts = inspect_pair(image, mask)
            location = f'{split}:{index}'
            image_path = row['image'].get('path') or ''
            mask_path = row['label'].get('path') or ''
            site = re.match(r'(site\d+)_', Path(image_path).name)
            if not site:
                errors.append('missing_site_identifier')
            else:
                sites.add(site[1])
                site_splits.setdefault(site[1], set()).add(split)
            if Path(image_path).stem.removesuffix('_leftImg8bit') != Path(mask_path).stem.removesuffix('_gtFine'):
                errors.append('image_mask_filename_mismatch')
            report['errors'].extend({'sample': location, 'error': e} for e in errors)
            if counts is not None:
                frequencies += counts
            digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if digest in seen:
                pair = [seen[digest], location]
                report['exact_duplicate_pairs'].append(pair)
                if seen[digest].split(':')[0] != split:
                    report['cross_split_duplicates'].append(pair)
            else:
                seen[digest] = location
            count += 1
        report['splits'][split] = {'images': count, 'sites': sorted(sites), 'pixel_counts_by_raw_id': frequencies.tolist()}
        if count != expected:
            report['errors'].append({'split': split, 'expected': expected, 'actual': count})
        print(f'Audited {split}: {count} images', flush=True)
    report['cross_split_sites'] = {site: sorted(splits) for site, splits in site_splits.items() if len(splits) > 1}
    report['passed_structural_checks'] = not report['errors'] and not report['cross_split_duplicates'] and not report['cross_split_sites']
    (ROOT / 'audit-report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'passed_structural_checks': report['passed_structural_checks'],
                      'errors': len(report['errors']),
                      'cross_split_duplicates': len(report['cross_split_duplicates'])}))
    if not report['passed_structural_checks']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
