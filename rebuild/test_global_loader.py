import random
import sqlite3

import pytest

from global_loader_prototype import build_cache, GlobalTrainingCache


def records(count=80):
    for i in range(count):
        yield {'image': {'path': f'site1_{i}_leftImg8bit.png', 'bytes': f'image{i}'.encode()},
               'label': {'path': f'site1_{i}_gtFine.png', 'bytes': f'mask{i}'.encode()}}


def test_global_cache_pairing_coverage_repeatability_and_rng_independence(tmp_path):
    path = tmp_path / 'cache.sqlite3'
    build_cache(records(), path, 'revision', 80)
    cache = GlobalTrainingCache(path, 'revision', 80)
    try:
        state = random.getstate()
        first = cache.order(0)
        assert random.getstate() == state
        assert first == cache.order(0) and first != cache.order(1)
        assert sorted(first) == list(range(80))
        source = list(records())
        assert list(cache.rows(0)) == [source[i] for i in first]
        with pytest.raises(IndexError):
            cache.get(80)
    finally:
        cache.close()
    with pytest.raises(ValueError):
        GlobalTrainingCache(path, 'wrong-revision', 80)


def test_corrupt_payload_is_rejected(tmp_path):
    path = tmp_path / 'cache.sqlite3'
    build_cache(records(2), path, 'r', 2)
    with sqlite3.connect(path) as db:
        db.execute('UPDATE samples SET mask=? WHERE id=0', (b'corrupted',))
    cache = GlobalTrainingCache(path, 'r', 2)
    try:
        with pytest.raises(ValueError, match='Corrupt'):
            cache.get(0)
    finally:
        cache.close()


def test_incomplete_or_misaligned_cache_is_not_published(tmp_path):
    path = tmp_path / 'incomplete.sqlite3'
    with pytest.raises(ValueError, match='Expected'):
        build_cache(records(2), path, 'r', 3)
    assert not path.exists()
    row = next(records(1))
    row['label']['path'] = 'different_gtFine.png'
    with pytest.raises(ValueError, match='filename'):
        build_cache([row], tmp_path / 'bad.sqlite3', 'r', 1)
