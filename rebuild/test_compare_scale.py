import numpy as np
import pytest
import torch
from PIL import Image

from compare_scale import center_box, predict, score


def test_center_crop_coordinates_match_same_spatial_region():
    assert center_box((2048, 1024)) == (768, 256, 1280, 768)
    assert center_box((1024, 2048)) == (256, 768, 768, 1280)
    with pytest.raises(ValueError):
        center_box((256, 1024))


def test_ignored_pixels_and_zero_coral_recall():
    result = score(np.array([[0, 3], [3, 13]], dtype=np.uint8),
                   np.array([[3, 13], [5, 13]], dtype=np.uint8))
    assert result['labeled_pixels'] == 3
    assert result['annotated_coral_pixels'] == 2
    assert result['predicted_coral_pixels'] == 0
    assert result['coral_recall'] == 0
    assert result['coral_precision'] is None
    assert score(np.array([[13]]), np.array([[3]]))['coral_recall'] is None


def test_resize_restoration_returns_raw_ids_and_correct_dimensions():
    class ConstantModel(torch.nn.Module):
        def forward(self, image):
            out = torch.zeros((1, 39, 2, 3))
            out[:, 2] = 10  # Channel 2 is dataset raw ID 3.
            return {'out': out}
    result = predict(ConstantModel(), Image.new('RGB', (16, 8)), 'cpu', (32, 24))
    assert result.shape == (24, 32)
    assert np.all(result == 3)
