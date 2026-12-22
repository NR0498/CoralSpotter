"""Torch-free inference pieces shared by the PyTorch and ONNX predictors.

Only NumPy and Pillow are imported here so the ONNX path can be deployed without PyTorch.
"""
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SCHEMA_VERSION = 1
MAX_INPUT_PIXELS = 40_000_000      # Refuse decompression-bomb sized uploads.
MIN_INPUT_SIDE = 64
LOW_CONFIDENCE = 0.5               # Max softmax probability below this counts as uncertain.
Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS


class InputError(ValueError):
    """The supplied image cannot be analysed; message is safe to show to users."""


@dataclass
class Prediction:
    label_map: np.ndarray      # uint8 H x W, raw dataset IDs 1-39
    confidence: np.ndarray     # float32 H x W, max softmax probability
    summary: dict

    def color_mask(self, palette):
        return Image.fromarray(palette[self.label_map])

    def overlay(self, image, palette, alpha=0.5):
        base = image.resize(self.label_map.shape[::-1], Image.Resampling.BILINEAR)
        return Image.blend(base, self.color_mask(palette), alpha)


def load_image(source):
    """Accept a path, raw bytes, or PIL image; apply EXIF orientation; return RGB."""
    try:
        if isinstance(source, Image.Image):
            image = source.copy()
        else:
            data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
            with Image.open(io.BytesIO(data)) as opened:
                opened.load()
                image = opened.copy()
    except Image.DecompressionBombError as error:
        raise InputError(f'Image exceeds {MAX_INPUT_PIXELS:,} pixels') from error
    except (OSError, SyntaxError) as error:
        raise InputError('File is not a readable image') from error
    image = ImageOps.exif_transpose(image)
    if image.width * image.height > MAX_INPUT_PIXELS:
        raise InputError(f'Image exceeds {MAX_INPUT_PIXELS:,} pixels')
    if min(image.size) < MIN_INPUT_SIDE:
        raise InputError(f'Image sides must be at least {MIN_INPUT_SIDE} pixels')
    return image.convert('RGB')


def model_input(image, max_size):
    """Shrink to fit max_size (W, H) exactly as validation does; never enlarges."""
    resized = image.copy()
    resized.thumbnail(tuple(max_size), Image.Resampling.BILINEAR)
    return resized


def normalise(image, mean, std):
    """PIL RGB -> float32 NCHW, matching torchvision to_tensor + normalize."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


def palette(labels):
    table = np.zeros((40, 3), dtype=np.uint8)
    for label in labels:
        table[label['id']] = label['color']
    return table


def summarise(image, label_map, confidence, model_info, labels, device, started, runtime):
    total = label_map.size
    counts = np.bincount(label_map.ravel(), minlength=40)
    coral_ids = [label['id'] for label in labels if label['is_coral']]
    coral = np.isin(label_map, coral_ids)
    categories = []
    for label in labels:
        count = int(counts[label['id']])
        if count:
            categories.append({**label, 'area_fraction': count / total,
                               'mean_confidence': float(confidence[label_map == label['id']].mean())})
    categories.sort(key=lambda item: item['area_fraction'], reverse=True)
    low_fraction = float((confidence < LOW_CONFIDENCE).mean())
    warnings = []
    if not model_info['release_approved']:
        warnings.append('Model is not release-approved; results are experimental.')
    if low_fraction > 0.5:
        warnings.append('Most pixels are low-confidence; the photo may differ from the training data.')
    if max(image.size) < 512:
        warnings.append('Image is small; fine structures may be missed.')
    return {'schema_version': SCHEMA_VERSION, 'model': model_info,
            'input': {'width': image.width, 'height': image.height},
            'output': {'width': int(label_map.shape[1]), 'height': int(label_map.shape[0]),
                       'label_encoding': 'raw dataset IDs 1-39'},
            'coral_cover_fraction': float(coral.mean()),
            'coral_mean_confidence': float(confidence[coral].mean()) if coral.any() else None,
            'mean_confidence': float(confidence.mean()),
            'low_confidence_fraction': low_fraction,
            'low_confidence_threshold': LOW_CONFIDENCE,
            'categories': categories,
            'warnings': warnings,
            'elapsed_seconds': time.perf_counter() - started,
            'device': device, 'runtime': runtime}


def save_outputs(prediction, image, table, folder, stem):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction.label_map).save(folder / f'{stem}.labels.png')
    prediction.color_mask(table).save(folder / f'{stem}.mask.png')
    prediction.overlay(image, table).save(folder / f'{stem}.overlay.jpg', quality=90)
    Image.fromarray((prediction.confidence * 255).astype(np.uint8)).save(folder / f'{stem}.confidence.png')
    (folder / f'{stem}.json').write_text(json.dumps(prediction.summary, indent=2))


def run_cli(predictor, images, output, output_max_side):
    for path in images:
        image = load_image(path)
        prediction = predictor.predict(image, output_max_side)
        save_outputs(prediction, image, predictor.palette, output, path.stem)
        summary = prediction.summary
        print(f'{path.name}: coral_cover={summary["coral_cover_fraction"]:.2%} '
              f'mean_confidence={summary["mean_confidence"]:.2f} '
              f'top={[c["name"] for c in summary["categories"][:3]]}', flush=True)
