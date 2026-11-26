"""Growing dataset of photos analysed on the dashboard (torch-free; NumPy, Pillow, SQLite).

Each consented analysis stores the photo (EXIF/GPS stripped), the model's label map and
confidence, the summary, and any user feedback. Model output is a *pseudo-label*, never
ground truth: items start 'unreviewed' and only reviewer-'accepted' items are exported.

  python rebuild/contributions.py stats
  python rebuild/contributions.py review <id> accepted|rejected
  python rebuild/contributions.py export --output rebuild/data/contributed

The export writes Coralscapes-shaped Parquet (image/label structs of PNG bytes) so
audit_dataset.decode can read it, plus manifest.json recording that labels are pseudo-labels.
"""
import argparse
import hashlib
import io
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT_STORE = ROOT / 'contributions'
SCHEMA_VERSION = 1
STATUSES = ('unreviewed', 'accepted', 'rejected')
RATINGS = ('correct', 'partly', 'wrong')
MAX_NOTES = 2000
LABEL_SOURCES = ('model_pseudo_label', 'human_corrected')
MIGRATIONS = {'label_source': "TEXT NOT NULL DEFAULT 'model_pseudo_label'", 'corrected_at': 'TEXT'}

SCHEMA = """
CREATE TABLE IF NOT EXISTS contributions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    pixel_sha256 TEXT NOT NULL UNIQUE,
    width INTEGER NOT NULL, height INTEGER NOT NULL,
    model_version TEXT, model_sha256 TEXT, runtime TEXT,
    coral_cover REAL, mean_confidence REAL,
    status TEXT NOT NULL DEFAULT 'unreviewed',
    rating TEXT, wrong_category_ids TEXT, notes TEXT,
    site TEXT, depth_m REAL, captured_on TEXT,
    times_submitted INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def pixel_digest(image):
    """Identity of decoded RGB pixels; the same function is used for Coralscapes images."""
    return hashlib.sha256(np.asarray(image).tobytes() + repr(image.size).encode()).hexdigest()


NEAR_DUPLICATE_MAD = 6.0   # mean |difference| on 0-255 32x32 RGB thumbnails; unrelated photos are far above this


def fingerprint(image):
    """32x32 RGB thumbnail (float32): survives JPEG re-encoding, resizing and metadata changes."""
    return np.asarray(image.convert('RGB').resize((32, 32), Image.Resampling.BOX), dtype=np.float32)


class DatasetIndex:
    """Exact digests and thumbnail fingerprints of every Coralscapes image, per split."""

    def __init__(self, digests, fingerprints):
        self.digests = digests              # split -> set of pixel digests
        self.fingerprints = fingerprints    # split -> float32 array [n, 32, 32, 3]

    def match(self, image, digest):
        """Return (split, 'exact'|'near') for a duplicate of a Coralscapes image, else None."""
        for split, digests in self.digests.items():
            if digest in digests:
                return split, 'exact'
        thumb = fingerprint(image)
        for split, prints in self.fingerprints.items():
            if len(prints) and np.abs(prints - thumb).mean(axis=(1, 2, 3)).min() < NEAR_DUPLICATE_MAD:
                return split, 'near'
        return None


def coralscapes_index(cache=ROOT / '.cache' / 'coralscapes-index.npz'):
    """Build (once per dataset revision) and load the duplicate-detection index."""
    from audit_dataset import ROOT as DATA_ROOT, rows, decode
    revision = json.loads((DATA_ROOT / 'audit-report.json').read_text())['revision']
    if cache.is_file():
        stored = np.load(cache, allow_pickle=False)
        if str(stored['revision']) == revision:
            splits = [str(x) for x in stored['splits']]
            return DatasetIndex({split: set(stored[f'{split}_digests'].tolist()) for split in splits},
                                {split: stored[f'{split}_prints'] for split in splits})
    arrays, splits = {'revision': np.array(revision), 'splits': np.array(['train', 'validation', 'test'])}, {}
    for split in ('train', 'validation', 'test'):
        digests, prints = [], []
        for row in rows(split):
            image = strip_metadata(decode(row['image']))
            digests.append(pixel_digest(image))
            prints.append(fingerprint(image))
        arrays[f'{split}_digests'] = np.array(digests)
        arrays[f'{split}_prints'] = np.stack(prints)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return coralscapes_index(cache)


def strip_metadata(image):
    """Copy pixels only, so EXIF (including GPS), ICC and text chunks are not retained."""
    clean = Image.new('RGB', image.size)
    clean.paste(image.convert('RGB'))
    return clean


class ContributionStore:
    def __init__(self, root=DEFAULT_STORE):
        self.root = Path(root)
        (self.root / 'items').mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.root / 'contributions.sqlite3', check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        columns = {row['name'] for row in self.db.execute('PRAGMA table_info(contributions)')}
        for column, definition in MIGRATIONS.items():
            if column not in columns:
                self.db.execute(f'ALTER TABLE contributions ADD COLUMN {column} {definition}')
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        self.db.commit()

    def close(self):
        self.db.close()

    def folder(self, item_id):
        if not isinstance(item_id, str) or len(item_id) != 32 or any(c not in '0123456789abcdef' for c in item_id):
            raise KeyError(item_id)   # also prevents path traversal through ids
        return self.root / 'items' / item_id

    def add(self, image, prediction, palette):
        """Store one analysis. Returns (id, created); resubmitting identical pixels reuses the item."""
        clean = strip_metadata(image)
        digest = pixel_digest(clean)
        summary, model = prediction.summary, prediction.summary['model']
        with self.lock:
            existing = self.db.execute('SELECT id FROM contributions WHERE pixel_sha256=?', (digest,)).fetchone()
            if existing:
                self.db.execute('UPDATE contributions SET times_submitted=times_submitted+1, updated_at=? WHERE id=?',
                                (now(), existing['id']))
                self.db.commit()
                return existing['id'], False
            item_id = uuid.uuid4().hex
            folder = self.folder(item_id)
            folder.mkdir()
            clean.save(folder / 'photo.png')
            Image.fromarray(prediction.label_map).save(folder / 'pseudo_label.png')
            Image.fromarray((prediction.confidence * 255).astype(np.uint8)).save(folder / 'confidence.png')
            prediction.overlay(clean, palette).save(folder / 'overlay.jpg', quality=85)
            thumb = clean.copy()
            thumb.thumbnail((320, 320))
            thumb.save(folder / 'thumb.jpg', quality=80)
            (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
            stamp = now()
            self.db.execute(
                'INSERT INTO contributions (id, created_at, pixel_sha256, width, height, model_version, model_sha256,'
                ' runtime, coral_cover, mean_confidence, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                (item_id, stamp, digest, clean.width, clean.height, model.get('model_version'),
                 model.get('onnx_sha256') or model.get('checkpoint_sha256'), summary.get('runtime'),
                 summary['coral_cover_fraction'], summary['mean_confidence'], stamp))
            self.db.commit()
            return item_id, True

    def feedback(self, item_id, rating=None, wrong_category_ids=None, notes=None, site=None, depth_m=None, captured_on=None):
        if rating is not None and rating not in RATINGS:
            raise ValueError(f'rating must be one of {RATINGS}')
        wrong = sorted({int(i) for i in (wrong_category_ids or [])})
        if any(not 1 <= i <= 39 for i in wrong):
            raise ValueError('wrong_category_ids must be raw IDs 1-39')
        if depth_m is not None and not 0 <= float(depth_m) <= 200:
            raise ValueError('depth_m must be between 0 and 200')
        fields = {'rating': rating, 'wrong_category_ids': json.dumps(wrong),
                  'notes': (notes or '')[:MAX_NOTES] or None, 'site': (site or '')[:200] or None,
                  'depth_m': None if depth_m is None else float(depth_m), 'captured_on': (captured_on or '')[:32] or None}
        return self._update(item_id, fields)

    def save_correction(self, item_id, png_bytes, palette):
        """Store a human-corrected label map (raw IDs 0-39, 0 = unlabelled) at the pseudo-label size."""
        folder = self.folder(item_id)
        self.get(item_id)
        try:
            with Image.open(io.BytesIO(png_bytes)) as opened:
                opened.load()
                label = np.asarray(opened.convert('RGB'))[..., 0] if opened.mode not in ('L', 'P') else np.asarray(opened)
        except (OSError, SyntaxError) as error:
            raise ValueError('Correction must be a PNG image') from error
        expected = Image.open(folder / 'pseudo_label.png').size
        if (label.shape[1], label.shape[0]) != expected:
            raise ValueError(f'Correction must be {expected[0]}x{expected[1]} pixels')
        if label.max(initial=0) > 39:
            raise ValueError('Label values must be raw IDs 0-39')
        label = label.astype(np.uint8)
        Image.fromarray(label).save(folder / 'corrected_label.png')
        photo = Image.open(folder / 'photo.png').convert('RGB').resize(expected, Image.Resampling.BILINEAR)
        Image.blend(photo, Image.fromarray(palette[label]), 0.5).save(folder / 'overlay.jpg', quality=85)
        return self._update(item_id, {'label_source': 'human_corrected', 'corrected_at': now()})

    def review(self, item_id, status):
        if status not in STATUSES:
            raise ValueError(f'status must be one of {STATUSES}')
        return self._update(item_id, {'status': status})

    def _update(self, item_id, fields):
        self.folder(item_id)
        with self.lock:
            assignments = ', '.join(f'{key}=?' for key in fields)
            cursor = self.db.execute(f'UPDATE contributions SET {assignments}, updated_at=? WHERE id=?',
                                     (*fields.values(), now(), item_id))
            self.db.commit()
        if not cursor.rowcount:
            raise KeyError(item_id)
        return self.get(item_id)

    def get(self, item_id):
        self.folder(item_id)
        row = self.db.execute('SELECT * FROM contributions WHERE id=?', (item_id,)).fetchone()
        if row is None:
            raise KeyError(item_id)
        return self._public(row)

    def list(self, limit=50, offset=0, status=None):
        limit, offset = max(1, min(int(limit), 200)), max(0, int(offset))
        where, params = ('WHERE status=?', (status,)) if status else ('', ())
        rows = self.db.execute(f'SELECT * FROM contributions {where} ORDER BY created_at DESC, id LIMIT ? OFFSET ?',
                               (*params, limit, offset)).fetchall()
        return [self._public(row) for row in rows]

    def stats(self):
        q = lambda sql, *p: self.db.execute(sql, p).fetchone()[0]
        by_status = {s: q('SELECT COUNT(*) FROM contributions WHERE status=?', s) for s in STATUSES}
        by_rating = {r: q('SELECT COUNT(*) FROM contributions WHERE rating=?', r) for r in RATINGS}
        daily = [dict(row) for row in self.db.execute(
            'SELECT substr(created_at,1,10) AS day, COUNT(*) AS count FROM contributions GROUP BY day ORDER BY day')]
        return {'schema_version': SCHEMA_VERSION, 'total': sum(by_status.values()), 'by_status': by_status,
                'by_rating': by_rating, 'with_feedback': q('SELECT COUNT(*) FROM contributions WHERE rating IS NOT NULL'),
                'mean_coral_cover': q('SELECT AVG(coral_cover) FROM contributions'),
                'submissions': q('SELECT COALESCE(SUM(times_submitted),0) FROM contributions'),
                'by_label_source': {s: q('SELECT COUNT(*) FROM contributions WHERE label_source=?', s) for s in LABEL_SOURCES},
                'daily': daily,
                'label_source': 'model pseudo-labels unless corrected by a person (human_corrected)'}

    @staticmethod
    def _public(row):
        item = dict(row)
        item.pop('pixel_sha256')
        item['wrong_category_ids'] = json.loads(item['wrong_category_ids'] or '[]')
        return item

    def export(self, output, statuses=('accepted',), dataset_index=None):
        """Write accepted items as Coralscapes-shaped Parquet for training (train.py --extra-train).

        Items that exactly or nearly match any Coralscapes image are excluded (validation/test
        leakage, or a weaker duplicate of a human-labelled training image). Pseudo-labels are
        resized to the photo, and pixels of categories the user marked wrong become ID 0
        (unlabelled), so training ignores them instead of learning the error.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        marks = ','.join('?' * len(statuses))
        rows = self.db.execute(f'SELECT * FROM contributions WHERE status IN ({marks}) ORDER BY created_at, id', statuses).fetchall()
        if dataset_index is None:
            dataset_index = coralscapes_index()
        excluded = {f'{split}_{kind}': 0 for split in dataset_index.digests for kind in ('exact', 'near')}
        records, ignored_pixels = [], 0
        sources = {source: 0 for source in LABEL_SOURCES}
        for row in rows:
            folder = self.folder(row['id'])
            photo = Image.open(folder / 'photo.png')
            duplicate = dataset_index.match(photo, row['pixel_sha256'])
            if duplicate:
                excluded['_'.join(duplicate)] += 1
                continue
            corrected = row['label_source'] == 'human_corrected'
            source_file = 'corrected_label.png' if corrected else 'pseudo_label.png'
            label = np.asarray(Image.open(folder / source_file).resize(photo.size, Image.Resampling.NEAREST)).copy()
            sources[row['label_source']] += 1
            wrong = [] if corrected else json.loads(row['wrong_category_ids'] or '[]')
            if wrong:
                mask = np.isin(label, wrong)
                ignored_pixels += int(mask.sum())
                label[mask] = 0
            buffer = io.BytesIO()
            Image.fromarray(label).save(buffer, format='PNG')
            records.append({'image': {'bytes': (folder / 'photo.png').read_bytes(), 'path': f'{row["id"]}.png'},
                            'label': {'bytes': buffer.getvalue(), 'path': f'{row["id"]}_label.png'},
                            'contribution_id': row['id'], 'label_source': row['label_source'],
                            'model_version': row['model_version'], 'rating': row['rating'],
                            'wrong_category_ids': row['wrong_category_ids'] or '[]', 'status': row['status']})
        struct = pa.struct([('bytes', pa.binary()), ('path', pa.string())])
        schema = pa.schema([('image', struct), ('label', struct), ('contribution_id', pa.string()),
                            ('label_source', pa.string()), ('model_version', pa.string()), ('rating', pa.string()),
                            ('wrong_category_ids', pa.string()), ('status', pa.string())])
        (output / 'data').mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist(records, schema=schema), output / 'data' / 'contributed-00000-of-00001.parquet')
        manifest = {'schema_version': SCHEMA_VERSION, 'generated_at': now(), 'items': len(records),
                    'statuses': list(statuses),
                    'label_source': ('mixed' if all(sources.values()) else
                                     'human_corrected' if sources['human_corrected'] else 'model_pseudo_label'),
                    'items_by_label_source': sources,
                    'dataset_duplicate_check': {'method': 'exact decoded-pixel SHA-256 and 32x32 thumbnail mean '
                                                          f'absolute difference < {NEAR_DUPLICATE_MAD} against every Coralscapes split',
                                                'excluded': excluded},
                    'wrong_category_pixels_set_unlabelled': ignored_pixels,
                    'warning': 'model_pseudo_label rows are model predictions accepted by a reviewer; human_corrected rows were '
                               'edited by a person in the dashboard but are not expert annotations. Keep separate from Coralscapes '
                               'splits; never use for validation or test scoring.'}
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--store', type=Path, default=DEFAULT_STORE)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('stats')
    review = commands.add_parser('review')
    review.add_argument('id')
    review.add_argument('status', choices=STATUSES)
    export = commands.add_parser('export')
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--include-unreviewed', action='store_true')
    args = parser.parse_args()
    store = ContributionStore(args.store)
    try:
        if args.command == 'stats':
            print(json.dumps(store.stats(), indent=2))
        elif args.command == 'review':
            print(json.dumps(store.review(args.id, args.status), indent=2))
        else:
            statuses = ('accepted', 'unreviewed') if args.include_unreviewed else ('accepted',)
            print(json.dumps(store.export(args.output, statuses), indent=2))
    finally:
        store.close()


if __name__ == '__main__':
    main()
