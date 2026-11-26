"""Export a validation-selected checkpoint to a self-contained ONNX bundle and verify it.

  python rebuild/export_onnx.py rebuild/artifacts/<run>/best.pt --output rebuild/onnx/<run>

Bundle: model.onnx (input 'image' float32 1x3xHxW normalised; outputs 'labels' uint8 1xHxW
raw IDs 1-39 and 'confidence' float32 1xHxW max softmax), model.json (labels, colours,
normalisation, size limits, provenance), verification.json. Softmax/argmax are inside the
graph, so runtimes receive two small maps instead of 39 logit channels. Predictions are at
model-input resolution (the image shrunk to fit inference_max_size). Never reads test data.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from inference_core import SCHEMA_VERSION, model_input, normalise
from model import segment_logits
from predict import Predictor

OPSET = 17


class LabelHead(nn.Module):
    def __init__(self, model, tta=False):
        super().__init__()
        self.model, self.tta = model, tta

    def forward(self, image):
        logits = segment_logits(self.model, image, self.tta)   # torchvision restores input H x W
        confidence, index = logits.softmax(1).max(1)
        return (index + 1).to(torch.uint8), confidence


def export(checkpoint, output, tta=False):
    predictor = Predictor(checkpoint, 'cpu', tta=tta)
    output.mkdir(parents=True, exist_ok=True)
    head = LabelHead(predictor.model, tta).eval()
    width, height = predictor.metadata['inference_max_size']
    example = torch.zeros(1, 3, height, width)
    onnx_path = output / 'model.onnx'
    torch.onnx.export(head, (example,), str(onnx_path), opset_version=OPSET, dynamo=False,
                      input_names=['image'], output_names=['labels', 'confidence'],
                      dynamic_axes={'image': {2: 'height', 3: 'width'},
                                    'labels': {1: 'height', 2: 'width'}, 'confidence': {1: 'height', 2: 'width'}})
    import onnx
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    info = predictor.model_info()
    info['onnx_sha256'] = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    bundle = {'schema_version': SCHEMA_VERSION, 'model': info, 'labels': predictor.labels,
              'mean': predictor.metadata['mean'], 'std': predictor.metadata['std'],
              'inference_max_size': predictor.metadata['inference_max_size'], 'opset': OPSET, 'tta': bool(tta),
              'input': {'name': 'image', 'dtype': 'float32', 'layout': 'NCHW', 'channels': 'RGB',
                        'preprocess': 'shrink to fit inference_max_size (bilinear, keep aspect), /255, (x-mean)/std'},
              'outputs': {'labels': 'uint8 1xHxW raw dataset IDs 1-39', 'confidence': 'float32 1xHxW max softmax probability'}}
    (output / 'model.json').write_text(json.dumps(bundle, indent=2))
    return predictor, bundle


def verify(predictor, output, images):
    """Compare ONNX Runtime against PyTorch on the same model input, and against full-resolution eval."""
    from onnx_predict import OnnxPredictor
    runtime = OnnxPredictor(output)
    results = []
    for name, image in images:
        small = model_input(image, predictor.metadata['inference_max_size'])
        with torch.inference_mode():
            logits = segment_logits(predictor.model, torch.from_numpy(normalise(small, predictor.metadata['mean'], predictor.metadata['std'])), predictor.tta)
            torch_conf, torch_index = logits.softmax(1).max(1)
        torch_labels = (torch_index[0] + 1).to(torch.uint8).numpy()
        onnx_result = runtime.predict(image)
        full = predictor.predict(image, output_max_side=max(image.size)).label_map
        upscaled = np.asarray(Image.fromarray(onnx_result.label_map).resize(image.size, Image.Resampling.NEAREST))
        results.append({'image': name, 'model_input_size': list(small.size),
                        'label_agreement_same_resolution': float((onnx_result.label_map == torch_labels).mean()),
                        'confidence_max_abs_diff': float(np.abs(onnx_result.confidence - torch_conf[0].numpy()).max()),
                        'label_agreement_vs_full_resolution_eval': float((upscaled == full).mean()),
                        'coral_cover_onnx': onnx_result.summary['coral_cover_fraction'],
                        'coral_cover_full_resolution': float(np.isin(full, [l['id'] for l in predictor.labels if l['is_coral']]).mean()),
                        'onnx_cpu_seconds': onnx_result.summary['elapsed_seconds']})
    report = {'images': results,
              'min_label_agreement_same_resolution': min(r['label_agreement_same_resolution'] for r in results),
              'min_label_agreement_vs_full_resolution_eval': min(r['label_agreement_vs_full_resolution_eval'] for r in results),
              'max_confidence_abs_diff': max(r['confidence_max_abs_diff'] for r in results),
              'onnx_bytes': (output / 'model.onnx').stat().st_size}
    (output / 'verification.json').write_text(json.dumps(report, indent=2))
    return report


def validation_images(count):
    from audit_dataset import rows, decode
    for index, row in enumerate(itertools.islice(rows('validation'), count)):
        yield f'validation:{index}', decode(row['image']).convert('RGB')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tta', action='store_true', help='Bake horizontal-flip test-time augmentation into the graph')
    parser.add_argument('--verify-images', type=int, default=5, help='Validation images to compare (0 skips)')
    args = parser.parse_args()
    torch.set_num_threads(4)
    predictor, bundle = export(args.checkpoint, args.output, args.tta)
    print(f'Exported {bundle["model"]["model_version"]} to {(args.output / "model.onnx").resolve()}', flush=True)
    if args.verify_images:
        report = verify(predictor, args.output, list(validation_images(args.verify_images)))
        print(json.dumps({k: v for k, v in report.items() if k != 'images'}, indent=2))


if __name__ == '__main__':
    main()
