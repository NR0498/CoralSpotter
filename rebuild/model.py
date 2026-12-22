"""Shared 39-class segmentation architecture and RGB preprocessing."""
import torch
from torch import nn
from torchvision.models.segmentation import (
    deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights,
)
from torchvision.transforms import functional as TF

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CORAL_IDS = [3, 4, 6, 16, 17, 19, 20, 21, 22, 23, 25, 27, 28, 31, 32, 33, 34, 36, 37]


def build_model(pretrained=False):
    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = deeplabv3_mobilenet_v3_large(weights=weights, weights_backbone=None,
                                       num_classes=21 if pretrained else 39, aux_loss=True)
    if pretrained:
        model.classifier[-1] = nn.Conv2d(256, 39, 1)
        # Obtain the auxiliary head's actual input width rather than assuming the backbone width.
        model.aux_classifier[-1] = nn.Conv2d(model.aux_classifier[0].out_channels, 39, 1)
    return model


def tensor_rgb(image):
    if image.mode != 'RGB':
        raise ValueError('Expected a PIL RGB image')
    return TF.normalize(TF.to_tensor(image), MEAN, STD)


def metrics(confusion):
    cm = confusion.double()
    tp = cm.diag()
    union = cm.sum(0) + cm.sum(1) - tp
    valid = union > 0
    iou = [float(tp[i] / union[i]) if valid[i] else None for i in range(39)]
    coral = torch.tensor([i - 1 for i in CORAL_IDS], device=cm.device)
    coral_tp = cm[coral][:, coral].sum()
    predicted = cm[:, coral].sum()
    actual = cm[coral].sum()
    return {'mean_iou': float((tp[valid] / union[valid]).mean()) if valid.any() else None,
            'per_class_iou': iou,
            'coral_precision': float(coral_tp / predicted) if predicted else None,
            'coral_recall': float(coral_tp / actual) if actual else None,
            'confusion_matrix': confusion.cpu().tolist()}


def segment_logits(model, x, tta=False):
    """Main-head logits at input size; with tta, average with the horizontally flipped pass."""
    logits = model(x)['out']
    if tta:
        logits = (logits + torch.flip(model(torch.flip(x, dims=[3]))['out'], dims=[3])) / 2
    return logits
