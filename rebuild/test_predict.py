import io

import numpy as np
import pytest
from PIL import Image

from conftest import write_checkpoint
from predict import InputError, Predictor, load_image, save_outputs


def photo(width=300, height=150):
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))


def test_prediction_shapes_labels_and_summary(predictor):
    result = predictor.predict(photo())
    assert result.label_map.shape == (150, 300) and result.label_map.dtype == np.uint8
    assert result.label_map.min() >= 1 and result.label_map.max() <= 39
    assert result.confidence.shape == (150, 300)
    assert ((result.confidence > 0) & (result.confidence <= 1)).all()
    summary = result.summary
    assert abs(sum(c['area_fraction'] for c in summary['categories']) - 1) < 1e-6
    assert summary['categories'] == sorted(summary['categories'], key=lambda c: -c['area_fraction'])
    assert summary['output'] == {'width': 300, 'height': 150, 'label_encoding': 'raw dataset IDs 1-39'}
    assert any('not release-approved' in w for w in summary['warnings'])
    assert summary['model']['model_version'] == 'test-model'


def test_output_size_is_capped_preserving_aspect(predictor):
    result = predictor.predict(photo(800, 400), output_max_side=200)
    assert result.label_map.shape == (100, 200)


def test_exif_orientation_is_applied():
    image = photo(200, 100)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees on display
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', exif=exif)
    assert load_image(buffer.getvalue()).size == (100, 200)


def test_rejects_unreadable_and_tiny_images():
    with pytest.raises(InputError):
        load_image(b'not an image')
    with pytest.raises(InputError):
        load_image(photo(32, 32))


def test_greyscale_and_rgba_inputs_are_converted(predictor):
    assert predictor.predict(photo().convert('L')).label_map.shape == (150, 300)
    assert predictor.predict(photo().convert('RGBA')).label_map.shape == (150, 300)


def test_tiny_checkpoint_is_refused(tmp_path):
    with pytest.raises(ValueError, match='not inference candidates'):
        Predictor(write_checkpoint(tmp_path / 'tiny.pt', tiny=True), 'cpu')


def test_saved_outputs_round_trip(predictor, tmp_path):
    image = photo()
    result = predictor.predict(image)
    save_outputs(result, image, predictor.palette, tmp_path, 'sample')
    labels = np.asarray(Image.open(tmp_path / 'sample.labels.png'))
    assert (labels == result.label_map).all()
    for suffix in ('mask.png', 'overlay.jpg', 'confidence.png', 'json'):
        assert (tmp_path / f'sample.{suffix}').is_file()
