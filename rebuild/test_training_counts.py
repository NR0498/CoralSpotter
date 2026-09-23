import torch

from train import target_counts


def test_sampled_counts_ignore_unlabeled_and_keep_class_mapping():
    target = torch.tensor([[[-1, 0, 2], [2, 38, -1]]])
    counts = target_counts(target)
    assert counts.shape == (39,)
    assert counts.sum().item() == 4
    assert counts[0].item() == 1
    assert counts[2].item() == 2
    assert counts[38].item() == 1
    assert target_counts(torch.full((2, 3), -1)).sum().item() == 0
