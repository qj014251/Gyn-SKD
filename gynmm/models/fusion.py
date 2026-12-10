from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from configs import base_hparams as H


class FusionModule(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        dim = H.PROJECTION_DIM
        if mode == "concat":
            self.output_dim = dim * 2
        elif mode == "gated":
            self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
            self.output_dim = dim
        elif mode == "token_region_cross_attention":
            self.text_to_image = nn.MultiheadAttention(
                dim, H.CROSS_ATTENTION_HEADS,
                dropout=H.CROSS_ATTENTION_DROPOUT,
                batch_first=True,
            )
            self.image_to_text = nn.MultiheadAttention(
                dim, H.CROSS_ATTENTION_HEADS,
                dropout=H.CROSS_ATTENTION_DROPOUT,
                batch_first=True,
            )
            self.text_norm = nn.LayerNorm(dim)
            self.image_norm = nn.LayerNorm(dim)
            self.image_position = nn.Parameter(torch.zeros(1, 256, dim))
            nn.init.normal_(self.image_position, std=0.02)
            self.output_dim = dim * 2
        else:
            raise ValueError(f"Unsupported fusion mode: {mode}")

    def forward(
        self,
        image_feature: torch.Tensor,
        text_feature: torch.Tensor,
        image_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.mode == "concat":
            return torch.cat([image_feature, text_feature], dim=1), None, None
        if self.mode == "gated":
            gate = self.gate(torch.cat([image_feature, text_feature], dim=1))
            fused = gate * text_feature + (1.0 - gate) * image_feature
            return fused, gate, None
        region_count = image_tokens.shape[1]
        if region_count > self.image_position.shape[1]:
            raise ValueError(f"Too many image tokens: {region_count}")
        image_tokens = image_tokens + self.image_position[:, :region_count, :]
        key_padding_mask = None if attention_mask is None else ~attention_mask.bool()
        text_from_image, text_to_image_weights = self.text_to_image(
            query=text_tokens,
            key=image_tokens,
            value=image_tokens,
            need_weights=True,
            average_attn_weights=False,
        )
        image_from_text, image_to_text_weights = self.image_to_text(
            query=image_tokens,
            key=text_tokens,
            value=text_tokens,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        text_enhanced = self.text_norm(text_tokens + text_from_image)
        image_enhanced = self.image_norm(image_tokens + image_from_text)
        if attention_mask is None:
            text_pooled = text_enhanced.mean(dim=1)
        else:
            mask = attention_mask.unsqueeze(-1).float()
            text_pooled = (text_enhanced * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        image_pooled = image_enhanced.mean(dim=1)
        # Store text->image weights because they directly map each text token to image regions.
        return (
            torch.cat([image_pooled, text_pooled], dim=1),
            None,
            text_to_image_weights,
        )
