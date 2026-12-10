from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import AutoModel

from configs import base_hparams as H


def _freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def _encoder_layers(model):
    if hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        return model.encoder.layer
    for name in ("bert", "roberta"):
        base = getattr(model, name, None)
        if base is not None and hasattr(base, "encoder") and hasattr(base.encoder, "layer"):
            return base.encoder.layer
    return None


class ImageEncoder(nn.Module):
    def __init__(self, backbone_name: str):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if H.USE_IMAGENET_PRETRAINED else None
            model = models.resnet18(weights=weights)
            self.features = nn.Sequential(
                model.conv1, model.bn1, model.relu, model.maxpool,
                model.layer1, model.layer2, model.layer3, model.layer4,
            )
            self.output_channels = model.fc.in_features
            self.target_layer = self.features[-1][-1]
        elif backbone_name == "vgg11":
            weights = models.VGG11_Weights.DEFAULT if H.USE_IMAGENET_PRETRAINED else None
            model = models.vgg11(weights=weights)
            self.features = model.features
            self.output_channels = 512
            self.target_layer = self.features[-3]
        elif backbone_name == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if H.USE_IMAGENET_PRETRAINED else None
            model = models.densenet121(weights=weights)
            self.features = model.features
            self.output_channels = model.classifier.in_features
            self.target_layer = self.features.denseblock4
        elif backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if H.USE_IMAGENET_PRETRAINED else None
            model = models.efficientnet_b0(weights=weights)
            self.features = model.features
            self.output_channels = model.classifier[1].in_features
            self.target_layer = self.features[-1]
        else:
            raise ValueError(f"Unsupported image backbone: {backbone_name}")

        self.projection = nn.Sequential(
            nn.Linear(self.output_channels, H.PROJECTION_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(H.PROJECTION_DROPOUT),
        )
        self.token_projection = nn.Linear(self.output_channels, H.PROJECTION_DIM)

    def forward(self, image: torch.Tensor):
        feature_map = self.features(image)
        if self.backbone_name == "densenet121":
            feature_map = F.relu(feature_map, inplace=False)
        pooled_before = feature_map.mean(dim=(2, 3))
        before_feature = self.projection(pooled_before)
        attended_map = feature_map
        pooled_after = attended_map.mean(dim=(2, 3))
        after_feature = self.projection(pooled_after)
        tokens = attended_map.flatten(2).transpose(1, 2)
        tokens = self.token_projection(tokens)
        return {
            "before_feature": before_feature,
            "after_feature": after_feature,
            "feature_map": attended_map,
            "tokens": tokens,
        }


class TextEncoder(nn.Module):
    def __init__(self, model_path: str):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_path)
        self._apply_freezing()
        hidden_size = int(self.bert.config.hidden_size)
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, H.PROJECTION_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(H.PROJECTION_DROPOUT),
        )
        self.token_projection = nn.Linear(hidden_size, H.PROJECTION_DIM)

    def _apply_freezing(self) -> None:
        if H.FREEZE_EMBEDDINGS:
            embeddings = getattr(self.bert, "embeddings", None)
            if embeddings is None and hasattr(self.bert, "bert"):
                embeddings = getattr(self.bert.bert, "embeddings", None)
            if embeddings is not None:
                _freeze_module(embeddings)
        layers = _encoder_layers(self.bert)
        if layers is not None:
            for layer in list(layers)[: int(H.FREEZE_ENCODER_LAYERS)]:
                _freeze_module(layer)

    def word_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.bert.get_input_embeddings()(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
        )
        hidden = outputs.last_hidden_state
        cls_feature = self.projection(hidden[:, 0, :])
        token_features = self.token_projection(hidden)
        return {
            "feature": cls_feature,
            "tokens": token_features,
            "hidden": hidden,
        }
