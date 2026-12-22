"""Export reviewer-accepted cloud contributions (Supabase) as a training set for train.py --extra-train.

  set SUPABASE_URL=https://<project>.supabase.co
  set SUPABASE_SERVICE_ROLE_KEY=...            (server key; run this on a trusted machine only)
  python -m cloud.export_accepted --output data/contributed-cloud      (from rebuild/)

Same safeguards and format as contributions.py export: items that exactly or nearly match any
Coralscapes image are dropped, human corrections are preferred over model pseudo-labels, and pixels
of categories a user marked wrong become ID 0 (ignored by the loss). Writes Coralscapes-shaped
Parquet plus manifest.json; never used for validation or test scoring.
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from contributions import NEAR_DUPLICATE_MAD, SCHEMA_VERSION, coralscapes_index
from .supabase_store import SupabaseStore

LABEL_SOURCES = ('model_pseudo_label', 'human_corrected')


def export(store, output, dataset_index=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    output = Path(output)
    (output / 'data').mkdir(parents=True, exist_ok=True)
    dataset_index = dataset_index or coralscapes_index()
    excluded = {f'{split}_{kind}': 0 for split in dataset_index.digests for kind in ('exact', 'near')}
    sources = {s: 0 for s in LABEL_SOURCES}
    records, ignored = [], 0
    for row in store.accepted():
        photo_bytes = store.download(row['id'], 'photo.jpg')
        photo = Image.open(io.BytesIO(photo_bytes)).convert('RGB')
        duplicate = dataset_index.match(photo, row.get('pixel_sha256', ''))
        if duplicate:
            excluded['_'.join(duplicate)] += 1
            continue
        corrected = row['label_source'] == 'human_corrected'
        label_bytes = store.download(row['id'], 'corrected_label.png' if corrected else 'pseudo_label.png')
        label = np.asarray(Image.open(io.BytesIO(label_bytes)).convert('L').resize(photo.size, Image.Resampling.NEAREST)).copy()
        wrong = [] if corrected else list(row.get('wrong_category_ids') or [])
        if wrong:
            mask = np.isin(label, wrong)
            ignored += int(mask.sum())
            label[mask] = 0
        sources[row['label_source']] += 1
        photo_png, label_png = io.BytesIO(), io.BytesIO()
        photo.save(photo_png, format='PNG')
        Image.fromarray(label).save(label_png, format='PNG')
        records.append({'image': {'bytes': photo_png.getvalue(), 'path': f'{row["id"]}.png'},
                        'label': {'bytes': label_png.getvalue(), 'path': f'{row["id"]}_label.png'},
                        'contribution_id': row['id'], 'label_source': row['label_source'],
                        'model_version': row.get('model_version'), 'rating': row.get('rating'),
                        'wrong_category_ids': json.dumps(wrong), 'status': row['status']})
    struct = pa.struct([('bytes', pa.binary()), ('path', pa.string())])
    schema = pa.schema([('image', struct), ('label', struct), ('contribution_id', pa.string()), ('label_source', pa.string()),
                        ('model_version', pa.string()), ('rating', pa.string()), ('wrong_category_ids', pa.string()), ('status', pa.string())])
    pq.write_table(pa.Table.from_pylist(records, schema=schema), output / 'data' / 'contributed-00000-of-00001.parquet')
    manifest = {'schema_version': SCHEMA_VERSION, 'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'source': 'supabase',
                'items': len(records), 'statuses': ['accepted'],
                'label_source': ('mixed' if all(sources.values()) else 'human_corrected' if sources['human_corrected'] else 'model_pseudo_label'),
                'items_by_label_source': sources,
                'dataset_duplicate_check': {'method': 'exact decoded-pixel SHA-256 and 32x32 thumbnail mean absolute difference '
                                                      f'< {NEAR_DUPLICATE_MAD} against every Coralscapes split', 'excluded': excluded},
                'wrong_category_pixels_set_unlabelled': ignored,
                'warning': 'Cloud contributions accepted by a reviewer; human_corrected rows were edited by a person but are not '
                           'expert annotations. Keep separate from Coralscapes splits; never use for validation or test scoring.'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(SupabaseStore(), args.output), indent=2))


if __name__ == '__main__':
    main()
