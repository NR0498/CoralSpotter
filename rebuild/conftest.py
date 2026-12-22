import json

import pytest
import torch

from audit_dataset import DATA
from model import build_model, MEAN, STD


def write_checkpoint(path, tiny=False):
    torch.manual_seed(0)
    metadata = {'architecture': 'deeplabv3_mobilenet_v3_large', 'num_classes': 39,
                'dataset_revision': 'test-revision', 'raw_ids': list(range(1, 40)),
                'id2label': json.loads((DATA / 'id2label.json').read_text()),
                'mean': MEAN, 'std': STD, 'inference_max_size': [256, 128],
                'config': {'tiny': tiny, 'epochs': 1, 'batch_size': 2, 'crop': 64, 'seed': 0},
                'evaluation': {'mean_iou': 0.1, 'coral_precision': 0.5, 'coral_recall': 0.5},
                'model_version': 'test-model', 'release_approved': False}
    torch.save({'state_dict': build_model().state_dict(), 'metadata': metadata}, path)
    return path


@pytest.fixture(scope='session')
def checkpoint(tmp_path_factory):
    return write_checkpoint(tmp_path_factory.mktemp('ckpt') / 'best.pt')


@pytest.fixture(scope='session')
def predictor(checkpoint):
    from predict import Predictor
    return Predictor(checkpoint, 'cpu')
