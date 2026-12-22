"""Torch-free predictor for an export_onnx.py bundle (NumPy, Pillow, onnxruntime only).

  python rebuild/onnx_predict.py rebuild/onnx/<run> photo.jpg --output out/

Returns the same PredictionSummary as predict.py. Output maps are at model-input resolution
(image shrunk to fit inference_max_size), optionally reduced further by output_max_side.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
from PIL import Image

from inference_core import Prediction, load_image, model_input, normalise, palette, run_cli, summarise


class OnnxPredictor:
    def __init__(self, bundle_dir, threads=4):
        bundle_dir = Path(bundle_dir)
        self.bundle = json.loads((bundle_dir / 'model.json').read_text())
        self.labels = self.bundle['labels']
        self.palette = palette(self.labels)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(bundle_dir / 'model.onnx'), options, providers=['CPUExecutionProvider'])
        # Attributes mirrored from Predictor so serve.py can use either.
        self.device = SimpleNamespace(type='cpu')
        self.metadata = {'model_version': self.bundle['model']['model_version']}

    def model_info(self):
        return {**self.bundle['model'], 'runtime': 'onnxruntime', 'tta': bool(self.bundle.get('tta'))}

    def predict(self, source, output_max_side=2048):
        started = time.perf_counter()
        image = load_image(source)
        small = model_input(image, self.bundle['inference_max_size'])
        labels, confidence = self.session.run(['labels', 'confidence'],
                                              {'image': normalise(small, self.bundle['mean'], self.bundle['std'])})
        label_map, confidence = labels[0], confidence[0].astype(np.float32)
        if max(label_map.shape) > output_max_side:
            scale = output_max_side / max(label_map.shape)
            size = (max(1, round(label_map.shape[1] * scale)), max(1, round(label_map.shape[0] * scale)))
            label_map = np.asarray(Image.fromarray(label_map).resize(size, Image.Resampling.NEAREST))
            confidence = np.asarray(Image.fromarray(confidence).resize(size, Image.Resampling.BILINEAR))
        summary = summarise(image, label_map, confidence, self.model_info(), self.labels, 'cpu', started, 'onnxruntime')
        return Prediction(label_map, confidence, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--output-max-side', type=int, default=2048)
    args = parser.parse_args()
    run_cli(OnnxPredictor(args.bundle), args.images, args.output, args.output_max_side)


if __name__ == '__main__':
    main()
