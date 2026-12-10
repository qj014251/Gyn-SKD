from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

import torch


@dataclass
class ModelOutput:
    logits: torch.Tensor
    image_feature_before_attention: Optional[torch.Tensor] = None
    image_feature_after_attention: Optional[torch.Tensor] = None
    text_feature: Optional[torch.Tensor] = None
    fused_feature: Optional[torch.Tensor] = None
    image_feature_map: Optional[torch.Tensor] = None
    image_tokens: Optional[torch.Tensor] = None
    text_tokens: Optional[torch.Tensor] = None
    cross_attention_weights: Optional[torch.Tensor] = None
    gate_weights: Optional[torch.Tensor] = None


@dataclass
class LossOutput:
    total_loss: torch.Tensor
    ce_loss: torch.Tensor
    focal_loss: torch.Tensor
    components: Dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class ModelSpec:
    task: str
    image_backbone: Optional[str] = None
    text_model_name: Optional[str] = None
    text_model_path: Optional[str] = None
    fusion_mode: Optional[str] = None
    code: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelSpec":
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in data.items() if key in allowed})
