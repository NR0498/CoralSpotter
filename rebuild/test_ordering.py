import io
import random

from PIL import Image

import train
from audit_ordering import consume_augmentation_rng, measure, replay_buffer


def test_rng_replay_matches_real_augmentation():
    def encoded(image):
        stream = io.BytesIO()
        image.save(stream, format='PNG')
        return {'bytes': stream.getvalue()}
    for size in [(80, 64), (65, 83)]:
        row = {'image': encoded(Image.new('RGB', size)), 'label': encoded(Image.new('L', size, 3))}
        for seed in range(5):
            random.seed(seed)
            train.sample(row, crop=32, augment=True)
            actual = random.getstate()
            random.seed(seed)
            consume_augmentation_rng(size, crop=32)
            assert random.getstate() == actual


def test_buffer_replay_covers_all_images_and_is_repeatable():
    records = [{'id': i, 'site': str(i // 40), 'size': (2048, 1024)} for i in range(160)]
    before = random.getstate()
    first = replay_buffer(records, epochs=2)
    assert random.getstate() == before
    assert first == replay_buffer(records, epochs=2)
    for order in first:
        assert sorted(r['id'] for r in order) == list(range(160))
    assert first[0] != first[1]


def test_order_metrics_for_fully_alternating_sites():
    order = [{'id': i, 'site': str(i % 2)} for i in range(128)]
    result = measure(order)
    assert result['adjacent_same_site_fraction'] == 0
    assert result['same_site_batch_fraction'] == 0
    assert result['longest_same_site_run'] == 1
    assert result['windows']['64']['mean_unique_sites'] == 2
    assert result['windows']['64']['mean_dominant_site_fraction'] == 0.5
