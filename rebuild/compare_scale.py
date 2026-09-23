"""Compare the same labeled pixels at different input scales/contexts; no training."""
import argparse
import hashlib
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from audit_dataset import DATA, rows, decode
from model import build_model, tensor_rgb, metrics, CORAL_IDS, MEAN, STD


def center_box(size, crop=512):
    width, height = size
    if min(size) < crop:
        raise ValueError('Image is smaller than the diagnostic crop')
    x, y = (width - crop) // 2, (height - crop) // 2
    return x, y, x + crop, y + crop


@torch.inference_mode()
def predict(model, image, device, output_size):
    logits = model(tensor_rgb(image)[None].to(device))['out']
    restored = torch.nn.functional.interpolate(
        logits, size=(output_size[1], output_size[0]), mode='bilinear', align_corners=False)
    return (restored.argmax(1)[0] + 1).cpu().numpy().astype(np.uint8)


def score(target, prediction):
    if target.shape != prediction.shape:
        raise ValueError('Prediction and target must cover identical coordinates')
    valid = target != 0
    if not np.isin(target, np.arange(40)).all() or not np.isin(prediction, np.arange(1, 40)).all():
        raise ValueError('Invalid raw label ID')
    cm = np.bincount(39 * (target[valid].astype(np.int64) - 1)
                     + prediction[valid].astype(np.int64) - 1, minlength=1521).reshape(39, 39)
    result = metrics(torch.from_numpy(cm))
    coral = np.array(CORAL_IDS) - 1
    result.update({'labeled_pixels': int(valid.sum()),
                   'annotated_coral_pixels': int(cm[coral].sum()),
                   'predicted_coral_pixels': int(cm[:, coral].sum()),
                   'correct_coral_pixels': int(cm[coral][:, coral].sum())})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--count', type=int, default=4, help='First N images per train/validation split (1-8)')
    args = parser.parse_args()
    if not 1 <= args.count <= 8:
        parser.error('--count must be between 1 and 8')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu')
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    metadata = checkpoint['metadata']
    if metadata['raw_ids'] != list(range(1, 40)) or metadata['mean'] != MEAN or metadata['std'] != STD:
        raise ValueError('Checkpoint label mapping or normalization is incompatible')
    model = build_model().to(args.device).eval()
    model.load_state_dict(checkpoint['state_dict'])
    names = metadata['id2label']
    colors = json.loads((DATA / 'label2color.json').read_text())
    palette = np.zeros((40, 3), dtype=np.uint8)
    for raw_id in range(1, 40):
        palette[raw_id] = colors[names[str(raw_id)]]
    output = args.checkpoint.parent / ('scale-review-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    output.mkdir(parents=True, exist_ok=False)
    modes = ['full_scene', 'crop_same_scale', 'crop_native']
    report = {'checkpoint': str(args.checkpoint.resolve()),
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'device': args.device, 'selection': f'First {args.count} train and validation images; central 512x512 region',
              'scope': 'Diagnostic sample, not a full-split evaluation. Same target pixels for all modes.',
              'limitations': ['Scale and context may both affect results.',
                              'Crop boundaries and interpolation can affect the context comparison.',
                              'Central crops can miss coral; zero annotated coral means recall is undefined.'],
              'samples': [], 'aggregate': {}}
    for split in ('train', 'validation'):
        sheet = Image.new('RGB', (5 * 256, args.count * 296), 'white')
        draw = ImageDraw.Draw(sheet)
        totals = {mode: np.zeros((39, 39), dtype=np.int64) for mode in modes}
        for index, row in enumerate(itertools.islice(rows(split), args.count)):
            photo = decode(row['image']).convert('RGB')
            raw_mask = np.asarray(decode(row['label']))
            x1, y1, x2, y2 = center_box(photo.size)
            crop = photo.crop((x1, y1, x2, y2))
            target = raw_mask[y1:y2, x1:x2]
            full_input = photo.copy()
            full_input.thumbnail(tuple(metadata['inference_max_size']), Image.Resampling.BILINEAR)
            scaled_size = (max(1, round(512 * full_input.width / photo.width)),
                           max(1, round(512 * full_input.height / photo.height)))
            predictions = {
                'full_scene': predict(model, full_input, args.device, photo.size)[y1:y2, x1:x2],
                'crop_same_scale': predict(model, crop.resize(scaled_size, Image.Resampling.BILINEAR), args.device, crop.size),
                'crop_native': predict(model, crop, args.device, crop.size),
            }
            sample = {'split': split, 'index': index, 'filename': row['image']['path'],
                      'box_xyxy': [x1, y1, x2, y2], 'full_input_size': list(full_input.size),
                      'same_scale_crop_input_size': list(scaled_size), 'native_crop_input_size': list(crop.size),
                      'metrics': {mode: score(target, pred) for mode, pred in predictions.items()}}
            report['samples'].append(sample)
            for mode, result in sample['metrics'].items():
                totals[mode] += np.array(result['confusion_matrix'])
                print(f'{split}:{index} {mode}: coral target={result["annotated_coral_pixels"]} '
                      f'predicted={result["predicted_coral_pixels"]} recall={result["coral_recall"]}', flush=True)
            panels = [('Photo crop', crop), ('Annotation', Image.fromarray(palette[target]))]
            panels += [(mode, Image.fromarray(palette[pred])) for mode, pred in predictions.items()]
            for column, (title, panel) in enumerate(panels):
                resized = panel.resize((256, 256), Image.Resampling.BILINEAR if column == 0 else Image.Resampling.NEAREST)
                sheet.paste(resized, (column * 256, index * 296 + 40))
                draw.text((column * 256 + 4, index * 296 + 8), f'{split}:{index} {title}', fill='black')
        report['aggregate'][split] = {mode: metrics(torch.from_numpy(cm)) for mode, cm in totals.items()}
        sheet.save(output / f'{split}.png')
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    print(f'Saved diagnostic to {output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
