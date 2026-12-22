"""Verified random-access cache, used by training only with --shuffle global.

The historical prototype module/cache names are retained for compatibility with
the existing cache, audit tools, and tests.
"""
import hashlib
import json
from pathlib import Path
import random
import sqlite3


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_pair(row):
    image_name, mask_name = row['image']['path'], row['label']['path']
    if Path(image_name).stem.removesuffix('_leftImg8bit') != Path(mask_name).stem.removesuffix('_gtFine'):
        raise ValueError('Image/mask filename mismatch')
    for key in ('image', 'label'):
        if not isinstance(row[key]['bytes'], bytes) or not row[key]['bytes']:
            raise ValueError('Missing embedded bytes')


def build_cache(source, path, revision, expected_count):
    """Copy original encoded bytes to a disposable cache; publish only when complete."""
    path = Path(path)
    if path.exists():
        raise FileExistsError('Use a new cache path; existing caches are never overwritten')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    if temporary.exists():
        raise FileExistsError('An incomplete cache exists; inspect it before rebuilding')
    connection = sqlite3.connect(temporary)
    try:
        connection.execute('CREATE TABLE samples (id INTEGER PRIMARY KEY, image_name TEXT UNIQUE, mask_name TEXT UNIQUE, image BLOB, mask BLOB, image_sha TEXT, mask_sha TEXT)')
        connection.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
        count = 0
        for count, row in enumerate(source, 1):
            validate_pair(row)
            image, mask = row['image']['bytes'], row['label']['bytes']
            connection.execute('INSERT INTO samples VALUES (?,?,?,?,?,?,?)',
                               (count - 1, row['image']['path'], row['label']['path'], image, mask, digest(image), digest(mask)))
            if count % 250 == 0:
                print(f'Cache preparation: {count} pairs', flush=True)
        if count != expected_count:
            raise ValueError(f'Expected {expected_count} pairs, found {count}')
        metadata = {'schema': 1, 'revision': revision, 'split': 'train', 'count': count}
        connection.execute('INSERT INTO metadata VALUES (?,?)', ('manifest', json.dumps(metadata)))
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()
    temporary.replace(path)


class GlobalTrainingCache:
    def __init__(self, path, revision, expected_count):
        self.connection = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
        try:
            self.connection.execute('PRAGMA cache_size=-16384')  # 16 MiB SQLite page cache.
            self.connection.execute('PRAGMA mmap_size=0')
            manifest = json.loads(self.connection.execute('SELECT value FROM metadata WHERE key=?', ('manifest',)).fetchone()[0])
            if manifest != {'schema': 1, 'revision': revision, 'split': 'train', 'count': expected_count}:
                raise ValueError('Cache provenance mismatch')
            ids = [r[0] for r in self.connection.execute('SELECT id FROM samples ORDER BY id')]
            if ids != list(range(expected_count)):
                raise ValueError('Cache IDs are incomplete')
            self.count = expected_count
        except BaseException:
            self.connection.close()
            raise

    def close(self):
        self.connection.close()

    def order(self, epoch, seed=42):
        if epoch < 0:
            raise ValueError('Epoch index must be nonnegative')
        order = list(range(self.count))
        random.Random(seed + epoch).shuffle(order)
        return order

    def get(self, index):
        result = self.connection.execute('SELECT image_name,mask_name,image,mask,image_sha,mask_sha FROM samples WHERE id=?', (index,)).fetchone()
        if result is None:
            raise IndexError(index)
        image_name, mask_name, image, mask, image_sha, mask_sha = result
        if digest(image) != image_sha or digest(mask) != mask_sha:
            raise ValueError(f'Corrupt cached bytes at index {index}')
        row = {'image': {'path': image_name, 'bytes': image}, 'label': {'path': mask_name, 'bytes': mask}}
        validate_pair(row)
        return row

    def rows(self, epoch, seed=42):
        for index in self.order(epoch, seed):
            yield self.get(index)
