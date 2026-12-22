"""Image handling for cloud contributions using Pillow only (keeps the Vercel function small).

Mirrors contributions.py: photos are re-encoded from pixels (no EXIF/GPS), identified by a SHA-256
of their RGB pixels, and paired with a label map of raw IDs 0-39 at the model's output size.
"""
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

MAX_PHOTO_SIDE = 2048
MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
LABELS_FILE = Path(__file__).resolve().parent / 'labels.json'


class MediaError(ValueError):
    """Upload content is unusable; the message is safe to show to users."""


def open_image(data, what):
    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            return opened.copy()
    except Image.DecompressionBombError as error:
        raise MediaError(f'{what} is too large') from error
    except (OSError, SyntaxError) as error:
        raise MediaError(f'{what} is not a readable image') from error


def clean_photo(data):
    """Return (RGB image without metadata, pixel SHA-256, JPEG bytes)."""
    image = ImageOps.exif_transpose(open_image(data, 'Photo')).convert('RGB')
    if min(image.size) < 64:
        raise MediaError('Photo sides must be at least 64 pixels')
    if max(image.size) > MAX_PHOTO_SIDE:
        image.thumbnail((MAX_PHOTO_SIDE, MAX_PHOTO_SIDE), Image.Resampling.LANCZOS)
    clean = Image.new('RGB', image.size)
    clean.paste(image)
    digest = hashlib.sha256(clean.tobytes() + repr(clean.size).encode()).hexdigest()
    buffer = io.BytesIO()
    clean.save(buffer, format='JPEG', quality=92, optimize=True)
    return clean, digest, buffer.getvalue()


def label_map(data, size=None, allow_zero=False):
    """Validate a label PNG (first channel used) and return it as an 'L' image."""
    image = open_image(data, 'Label map')
    label = image if image.mode in ('L', 'P') else image.convert('RGB').getchannel(0)
    label = label.convert('L') if label.mode != 'L' else label
    if size and label.size != tuple(size):
        raise MediaError(f'Label map must be {size[0]}x{size[1]} pixels')
    low, high = label.getextrema()
    if high > 39 or (not allow_zero and low < 1):
        raise MediaError('Label values must be raw IDs 1-39' + (' (0 allowed for unlabelled)' if allow_zero else ''))
    return label


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG', optimize=True)
    return buffer.getvalue()


def thumbnail_bytes(photo):
    thumb = photo.copy()
    thumb.thumbnail((320, 320))
    buffer = io.BytesIO()
    thumb.save(buffer, format='JPEG', quality=80)
    return buffer.getvalue()


def _palette():
    flat = [0, 0, 0] * 256
    for label in json.loads(LABELS_FILE.read_text()):
        flat[label['id'] * 3:label['id'] * 3 + 3] = label['color']
    return flat


def overlay_bytes(photo, label):
    """50% blend of the photo with the label map in the official Coralscapes palette."""
    coloured = label.copy().convert('P')
    coloured.putpalette(_palette())
    base = photo.resize(label.size, Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    Image.blend(base, coloured.convert('RGB'), 0.5).save(buffer, format='JPEG', quality=85)
    return buffer.getvalue()
