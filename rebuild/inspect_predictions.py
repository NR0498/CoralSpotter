"""Render fixed train/validation examples for diagnosis; never reads test images."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from audit_dataset import DATA, rows, decode
from model import build_model, tensor_rgb, CORAL_IDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    metadata = checkpoint['metadata']
    if metadata['raw_ids'] != list(range(1, 40)):
        raise ValueError('Unsupported checkpoint label mapping')
    model = build_model().to(args.device).eval()
    model.load_state_dict(checkpoint['state_dict'])
    names = metadata['id2label']
    colors = json.loads((DATA / 'label2color.json').read_text())
    palette = np.zeros((40, 3), dtype=np.uint8)
    for raw_id in range(1, 40):
        palette[raw_id] = colors[names[str(raw_id)]]
    output = args.checkpoint.parent / 'prediction-review'
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for split in ('train', 'validation'):
        sheet = Image.new('RGB', (1536, 4 * 288), 'white')
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(itertools.islice(rows(split), 4)):
            photo = decode(row['image']).convert('RGB')
            target = np.asarray(decode(row['label']))
            resized = photo.copy()
            resized.thumbnail(tuple(metadata['inference_max_size']), Image.Resampling.BILINEAR)
            with torch.inference_mode():
                logits = model(tensor_rgb(resized)[None].to(args.device))['out']
                logits = torch.nn.functional.interpolate(
                    logits, size=target.shape, mode='bilinear', align_corners=False)
                prediction = (logits.argmax(1)[0] + 1).cpu().numpy()
            valid = target != 0
            count = int(valid.sum())
            summary = {'split': split, 'index': index, 'filename': row['image']['path'],
                       'scope': 'All fractions exclude unlabeled target pixels',
                       'predicted_coral_fraction': float(np.isin(prediction[valid], CORAL_IDS).mean()) if count else None,
                       'annotated_coral_fraction': float(np.isin(target[valid], CORAL_IDS).mean()) if count else None,
                       'predicted_labels': [names[str(i)] for i in np.unique(prediction[valid])]}
            summaries.append(summary)
            for column, (title, panel) in enumerate([
                ('Photograph', photo), ('Annotation (black = ignored)', Image.fromarray(palette[target])),
                ('Prediction', Image.fromarray(palette[prediction])),
            ]):
                panel.thumbnail((512, 256), Image.Resampling.NEAREST if column else Image.Resampling.BILINEAR)
                sheet.paste(panel, (column * 512, index * 288 + 32))
                draw.text((column * 512 + 5, index * 288 + 8), f'{split}:{index} - {title}', fill='black')
            print(json.dumps(summary), flush=True)
        sheet.save(output / f'{split}.jpg', quality=95)
    (output / 'summary.json').write_text(json.dumps(summaries, indent=2))
    print(f'Review images saved to {output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
