from __future__ import annotations

import torch
import torch.nn as nn

from configs import base_hparams as H
from ..types import ModelOutput, ModelSpec
from .encoders import ImageEncoder, TextEncoder
from .fusion import FusionModule


class ClassificationHead(nn.Module):
    """Classification head: input -> 512 -> 256 -> 2."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 512)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(H.CLASSIFIER_DROPOUT)
        self.linear2 = nn.Linear(512, 256)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(H.CLASSIFIER_DROPOUT)
        self.output = nn.Linear(256, 2)

    def forward(self, feature: torch.Tensor):
        hidden_512 = self.dropout1(self.relu1(self.linear1(feature)))
        hidden_256 = self.dropout2(self.relu2(self.linear2(hidden_512)))
        logits = self.output(hidden_256)
        return logits, hidden_512, hidden_256


class ImageClassifier(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        self.image_encoder = ImageEncoder(backbone)
        self.classifier = ClassificationHead(H.PROJECTION_DIM)

    @property
    def target_layer(self):
        return self.image_encoder.target_layer

    def forward(self, image=None, **kwargs):
        encoded = self.image_encoder(image)
        logits, hidden_512, _ = self.classifier(encoded["after_feature"])
        return ModelOutput(
            logits=logits,
            image_feature_before_attention=encoded["before_feature"],
            image_feature_after_attention=encoded["after_feature"],
            fused_feature=hidden_512,
            image_feature_map=encoded["feature_map"],
            image_tokens=encoded["tokens"],
        )


class TextClassifier(nn.Module):
    def __init__(self, model_path: str):
        super().__init__()
        self.text_encoder = TextEncoder(model_path)
        self.classifier = ClassificationHead(H.PROJECTION_DIM)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        encoded = self.text_encoder(input_ids, attention_mask, inputs_embeds)
        logits, hidden_512, _ = self.classifier(encoded["feature"])
        return ModelOutput(
            logits=logits,
            text_feature=encoded["feature"],
            text_tokens=encoded["tokens"],
            fused_feature=hidden_512,
        )


class MultiModalClassifier(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        if not spec.image_backbone or not spec.text_model_path or not spec.fusion_mode:
            raise ValueError("Multimodal spec requires image, text and fusion settings.")
        self.spec = spec
        self.image_encoder = ImageEncoder(spec.image_backbone)
        self.text_encoder = TextEncoder(spec.text_model_path)
        self.fusion = FusionModule(spec.fusion_mode)
        self.classifier = ClassificationHead(self.fusion.output_dim)

    @property
    def target_layer(self):
        return self.image_encoder.target_layer

    def forward(
        self,
        image=None,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        **kwargs,
    ):
        image_encoded = self.image_encoder(image)
        text_encoded = self.text_encoder(input_ids, attention_mask, inputs_embeds)
        fused, gate, cross_weights = self.fusion(
            image_encoded["after_feature"],
            text_encoded["feature"],
            image_encoded["tokens"],
            text_encoded["tokens"],
            attention_mask,
        )
        logits, hidden_512, _ = self.classifier(fused)
        return ModelOutput(
            logits=logits,
            image_feature_before_attention=image_encoded["before_feature"],
            image_feature_after_attention=image_encoded["after_feature"],
            text_feature=text_encoded["feature"],
            fused_feature=hidden_512,
            image_feature_map=image_encoded["feature_map"],
            image_tokens=image_encoded["tokens"],
            text_tokens=text_encoded["tokens"],
            cross_attention_weights=cross_weights,
            gate_weights=gate,
        )


def build_model(spec: ModelSpec) -> nn.Module:
    if spec.task == "image":
        return ImageClassifier(spec.image_backbone or "")
    if spec.task == "text":
        return TextClassifier(spec.text_model_path or "")
    if spec.task == "multimodal":
        return MultiModalClassifier(spec)
    raise ValueError(f"Unsupported task: {spec.task}")
