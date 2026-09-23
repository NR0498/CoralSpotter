import torch
from model import metrics


def test_iou_and_coral_group_metrics_use_correct_axes():
    confusion = torch.zeros((39, 39), dtype=torch.int64)
    # Raw ID 3 is coral; raw ID 1 is seagrass.
    confusion[2, 2] = 6
    confusion[2, 0] = 2
    confusion[0, 2] = 4
    result = metrics(confusion)
    assert result['coral_precision'] == 0.6
    assert result['coral_recall'] == 0.75
    assert result['per_class_iou'][2] == 0.5
    assert result['per_class_iou'][1] is None
    assert result['mean_iou'] == 0.25


def test_absent_coral_does_not_invent_perfect_precision():
    confusion = torch.zeros((39, 39), dtype=torch.int64)
    confusion[0, 0] = 10
    result = metrics(confusion)
    assert result['coral_precision'] is None
    assert result['coral_recall'] is None
    assert result['mean_iou'] == 1
