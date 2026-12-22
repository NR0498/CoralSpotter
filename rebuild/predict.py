"""Single-image PyTorch inference shared by the CLI, the HTTP service, and tests.

Preprocessing matches validation in train.evaluate: RGB, ImageNet normalisation, the image
shrunk to fit metadata['inference_max_size'], logits resized back before argmax. Predictions
are raw dataset IDs 1-39 (0 is never predicted). Never reads dataset splits.
For a torch-free runtime see export_onnx.py / onnx_predict.py.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from audit_dataset import DATA
from inference_core import (InputError, Prediction, load_image, model_input, palette,  # noqa: F401 (re-exported)
                            run_cli, save_outputs, summarise, SCHEMA_VERSION, LOW_CONFIDENCE)
from model import build_model, tensor_rgb, segment_logits, CORAL_IDS


def label_table(id2label):
    colors = json.loads((DATA / 'label2color.json').read_text())
    return [{'id': raw_id, 'name': id2label[str(raw_id)], 'color': colors[id2label[str(raw_id)]],
             'is_coral': raw_id in CORAL_IDS} for raw_id in range(1, 40)]


def model_info_from(metadata, checkpoint_sha256):
    evaluation = metadata.get('evaluation', {})
    return {'model_version': metadata.get('model_version'),
            'architecture': metadata['architecture'],
            'checkpoint_sha256': checkpoint_sha256,
            'dataset_revision': metadata['dataset_revision'],
            'release_approved': bool(metadata.get('release_approved')),
            'validation': {key: evaluation.get(key) for key in ('mean_iou', 'coral_precision', 'coral_recall')},
            'inference_max_size': metadata['inference_max_size']}


class Predictor:
    def __init__(self, checkpoint_path, device=None, tta=False):
        self.tta = bool(tta)
        checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        self.metadata = checkpoint['metadata']
        if self.metadata.get('raw_ids') != list(range(1, 40)):
            raise ValueError('Unsupported checkpoint label mapping')
        if self.metadata['config'].get('tiny') or self.metadata['config'].get('smoke'):
            raise ValueError('Tiny-overfit and smoke checkpoints are not inference candidates')
        self.model = build_model().to(self.device).eval()
        self.model.load_state_dict(checkpoint['state_dict'])
        self.checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        self.labels = label_table(self.metadata['id2label'])
        self.palette = palette(self.labels)

    def model_info(self):
        return {**model_info_from(self.metadata, self.checkpoint_sha256), 'runtime': 'pytorch', 'tta': self.tta}

    @torch.inference_mode()
    def predict(self, source, output_max_side=2048):
        started = time.perf_counter()
        image = load_image(source)
        # Output grid: original size, capped so 39-channel upsampling stays bounded in memory.
        scale = min(1.0, output_max_side / max(image.size))
        out_w, out_h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
        small = model_input(image, self.metadata['inference_max_size'])
        logits = segment_logits(self.model, tensor_rgb(small).unsqueeze(0).to(self.device), self.tta)
        logits = torch.nn.functional.interpolate(logits.float(), size=(out_h, out_w), mode='bilinear', align_corners=False)
        confidence, index = logits.softmax(1)[0].max(0)
        label_map = (index + 1).to(torch.uint8).cpu().numpy()
        confidence = confidence.cpu().numpy().astype(np.float32)
        summary = summarise(image, label_map, confidence, self.model_info(), self.labels,
                            self.device.type, started, 'pytorch')
        return Prediction(label_map, confidence, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--output-max-side', type=int, default=2048)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run_cli(Predictor(args.checkpoint, args.device), args.images, args.output, args.output_max_side)


if __name__ == '__main__':
    main()
