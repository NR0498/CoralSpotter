import numpy as np
from PIL import Image
from audit_dataset import inspect_pair


def test_raw_zero_is_allowed_but_unknown_ids_are_rejected():
    image = Image.new('RGB', (2, 2))
    valid = Image.fromarray(np.array([[0, 1], [38, 39]], dtype=np.uint8))
    errors, counts = inspect_pair(image, valid)
    assert errors == [] and counts[0] == 1 and counts[39] == 1
    invalid = Image.fromarray(np.array([[0, 1], [39, 40]], dtype=np.uint8))
    assert 'labels_outside_0_to_39' in inspect_pair(image, invalid)[0]


def test_misalignment_and_rgb_masks_are_rejected():
    image = Image.new('RGB', (4, 2))
    assert 'image_mask_size_mismatch' in inspect_pair(image, Image.new('L', (2, 4)))[0]
    assert 'mask_not_single_channel' in inspect_pair(image, image)[0]
