"""Focal loss used for all classifiers in the manuscript."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from configs import base_hparams as H
from .types import LossOutput, ModelOutput, ModelSpec

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        index = targets.long().unsqueeze(1)
        target_log_prob = log_probs.gather(1, index).squeeze(1)
        target_prob = probs.gather(1, index).squeeze(1)
        return (-((1.0 - target_prob) ** self.gamma) * target_log_prob).mean()


class ExperimentLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.focal = FocalLoss(H.FOCAL_GAMMA)

    def forward(self, output: ModelOutput, labels: torch.Tensor) -> LossOutput:
        ce = F.cross_entropy(output.logits, labels.long())
        focal = self.focal(output.logits, labels)
        return LossOutput(focal, ce, focal, {})

def build_loss(spec: ModelSpec) -> ExperimentLoss:
    return ExperimentLoss()
