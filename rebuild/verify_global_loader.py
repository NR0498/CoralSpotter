"""Read-only source verification of an isolated global-loader cache; no training."""
import ctypes
import hashlib
import io
import json
import random
import time
from datetime import datetime

import numpy as np
from PIL import Image
import torch

from audit_dataset import ROOT, DATA, rows, decode, inspect_pair
from audit_ordering import measure
from global_loader_prototype import build_cache, GlobalTrainingCache, digest
import train


def process_peak_mib():
    # Windows native counters include Python and native libraries, unlike tracemalloc.
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ['peak', 'working', 'pool_peak', 'pool', 'nonpage_peak', 'nonpage', 'page', 'page_peak']]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
    api.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not api(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak / 1024 ** 2


def fingerprint(row):
    return {key: {'path': row[key]['path'], 'sha256': digest(row[key]['bytes'])} for key in ['image', 'label']}


def main():
    torch.set_num_threads(4)
    audit = json.loads((ROOT / 'artifacts/ordering-audit/report.json').read_text())
    revision = audit['dataset_revision']
    output = ROOT / 'artifacts' / ('global-loader-verification-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    output.mkdir(parents=True, exist_ok=False)
    source_hash = digest((ROOT / 'train.py').read_bytes())
    peak_before = process_peak_mib()
    cache_path = ROOT / '.cache' / 'global-loader-prototype.sqlite3'
    start = time.perf_counter()
    built = not cache_path.exists()
    if built:
        build_cache(rows('train'), cache_path, revision, 1517)
    build_seconds = time.perf_counter() - start
    cache = GlobalTrainingCache(cache_path, revision, 1517)
    try:
        expected = []
        fixture_indices = set(np.linspace(0, 1516, 16, dtype=int).tolist())
        fixtures = {}
        start = time.perf_counter()
        for index, row in enumerate(rows('train')):
            expected.append(fingerprint(row))
            if index in fixture_indices:
                fixtures[index] = row
        sequential_seconds = time.perf_counter() - start
        assert len(expected) == 1517
        start = time.perf_counter()
        seen = []
        for position, index in enumerate(cache.order(0), 1):
            row = cache.get(index)
            assert fingerprint(row) == expected[index], f'Original source mismatch at {index}'
            seen.append(index)
            if position % 250 == 0:
                print(f'Random-read/source-byte comparison: {position}/1517', flush=True)
        random_seconds = time.perf_counter() - start
        assert sorted(seen) == list(range(1517))
        start = time.perf_counter()
        # Decode every cached pair; this is a separate correctness pass, not an I/O benchmark.
        for position, row in enumerate(cache.rows(0), 1):
            errors, _ = inspect_pair(decode(row['image']), decode(row['label']))
            assert not errors, errors
            if position % 250 == 0:
                print(f'Full image/mask decode and alignment checks: {position}/1517', flush=True)
        decoding_seconds = time.perf_counter() - start
        for index, original in fixtures.items():
            random.seed(1000 + index)
            original_x, original_y = train.sample(original, 512, True)
            random.seed(1000 + index)
            cached_x, cached_y = train.sample(cache.get(index), 512, True)
            assert torch.equal(original_x, cached_x) and torch.equal(original_y, cached_y)
        orders = []
        state = random.getstate()
        for epoch in range(10):
            order = cache.order(epoch)
            assert order == audit['results']['global'][epoch]['order_ids']
            assert sorted(order) == list(range(1517))
            assert order == cache.order(epoch)
            orders.append(measure([audit['training_index'][i] for i in order]))
        assert random.getstate() == state
        assert len({tuple(cache.order(epoch)) for epoch in range(10)}) == 10
        assert digest((ROOT / 'train.py').read_bytes()) == source_hash
        report = {
            'passed': True, 'dataset_revision': revision, 'pairs_verified': 1517,
            'validation_test_images_loaded': 0, 'epochs_order_verified': 10,
            'augmented_tensor_parity_samples': 16, 'cache_built_this_run': built,
            'cache_bytes': cache_path.stat().st_size, 'cache_build_or_reuse_seconds': build_seconds,
            'sequential_source_read_and_hash_seconds': sequential_seconds,
            'random_cache_read_and_verify_seconds': random_seconds,
            'full_cached_decode_and_validation_seconds': decoding_seconds,
            'process_peak_mib_before': peak_before, 'process_peak_mib_after': process_peak_mib(),
            'train_source_sha256_unchanged': source_hash, 'orders': orders,
            'limitations': ['This verifies data handling, not model accuracy or GPU training throughput.',
                            'Timing is one local pass per method with unequal filesystem warmth; cache reads also verify stored hashes.',
                            'Process peak is lifetime working set including imports, cache preparation, fixtures, and native libraries; it is not isolated loader memory.',
                            'Prototype is single-process and not integrated into train.py; multiprocessing/resume are not verified.',
                            'Independent order RNG avoids consuming augmentation RNG; a future experiment must document the changed crop sequence or explicitly control it.']}
        (output / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({k: v for k, v in report.items() if k not in ['orders', 'limitations']}, indent=2), flush=True)
        print(f'Saved report: {output / "report.json"}', flush=True)
    finally:
        cache.close()


if __name__ == '__main__':
    main()
