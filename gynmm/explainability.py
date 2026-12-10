from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from configs import base_hparams as H
from configs import experiment as E
from .datasets import ExperimentDataset, create_tokenizer
from .models.model import build_model
from .types import ModelSpec
from .utils import ensure_dir, save_json
from .visualization import (
    plot_gate_distribution,
    plot_probability_distribution,
)


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        # Full backward hooks cannot traverse in-place ReLU views (notably VGG).
        # This preserves numerical values; only explained-model memory behavior changes.
        for module in model.modules():
            if isinstance(module, torch.nn.ReLU):
                module.inplace = False
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()

    def __call__(self, batch: Dict, target_class: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        output = self.model(
            image=batch.get("image"),
            input_ids=batch.get("input_ids"),
            attention_mask=batch.get("attention_mask"),
        )
        output.logits[:, target_class].sum().backward()
        activations = self.activations
        gradients = self.gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(H.IMAGE_SIZE, H.IMAGE_SIZE), mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-12)
        return cam


def _tensor_batch(item: Dict, device: torch.device) -> Dict:
    result = {}
    for key, value in item.items():
        if torch.is_tensor(value):
            result[key] = value.unsqueeze(0).to(device)
        else:
            result[key] = value
    return result


def _original_image(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((H.IMAGE_SIZE, H.IMAGE_SIZE))) / 255.0


def _save_overlay(image: np.ndarray, heatmap: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.imshow(image)
    ax.imshow(heatmap, cmap="jet", alpha=0.45)
    ax.axis("off")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=H.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def _integrated_gradients_text(model, batch: Dict, steps: int) -> np.ndarray:
    text_encoder = model.text_encoder
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    embeddings = text_encoder.word_embeddings(input_ids).detach()
    baseline = torch.zeros_like(embeddings)
    gradients = []
    for alpha in torch.linspace(0.0, 1.0, steps, device=embeddings.device):
        interpolated = (baseline + alpha * (embeddings - baseline)).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        output = model(
            image=batch.get("image"),
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=interpolated,
        )
        score = output.logits[:, H.IG_TARGET_CLASS].sum()
        gradient = torch.autograd.grad(score, interpolated)[0]
        gradients.append(gradient.detach())
    average_gradient = torch.stack(gradients).mean(dim=0)
    attribution = ((embeddings - baseline) * average_gradient).sum(dim=-1).squeeze(0)
    attribution = attribution.detach().cpu().numpy()
    attribution = attribution / (np.max(np.abs(attribution)) + 1e-12)
    return attribution


def _save_text_ig(tokenizer, text: str, scores: np.ndarray, out_dir: Path, sample_id: str, meta: Dict) -> None:
    encoded = tokenizer(
        text,
        max_length=H.TEXT_MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_offsets_mapping=True,
        return_attention_mask=True,
    )
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
    offsets = encoded["offset_mapping"]
    mask = np.asarray(encoded["attention_mask"], dtype=bool)
    rows = []
    spans = []
    for index, (token, (start, end), keep) in enumerate(zip(tokens, offsets, mask)):
        if not keep or start == end or index >= len(scores):
            continue
        score = float(scores[index])
        fragment = text[int(start):int(end)]
        rows.append({"token_index": index, "token": token, "text": fragment, "start": start, "end": end, "score": score})
        spans.append((int(start), int(end), score))
    ensure_dir(out_dir)
    pd.DataFrame(rows).to_csv(out_dir / f"{sample_id}_token_scores.csv", index=False, encoding="utf-8-sig")

    pieces, cursor = [], 0
    for start, end, score in sorted(spans):
        if start < cursor:
            continue
        pieces.append(html.escape(text[cursor:start]))
        fragment = html.escape(text[start:end])
        if score >= 0:
            alpha = 0.15 + 0.70 * min(abs(score), 1.0)
            colour = f"rgba(255,210,0,{alpha:.3f})"
        else:
            alpha = 0.10 + 0.60 * min(abs(score), 1.0)
            colour = f"rgba(80,150,255,{alpha:.3f})"
        pieces.append(f'<span title="IG={score:.4f}" style="background:{colour}">{fragment}</span>')
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    document = f"""<!doctype html><meta charset='utf-8'><title>{sample_id}</title>
<style>body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1100px;margin:30px auto;line-height:1.9;padding:0 18px}}.meta{{background:#f4f4f4;padding:12px;border-radius:8px}}.text{{white-space:pre-wrap;margin-top:18px;word-break:break-word}}</style>
<div class='meta'><b>{sample_id}</b><br>true={meta['label']} pred={meta['prediction']} p1={meta['probability']:.4f}<br>Yellow: positive contribution; blue: negative contribution.</div>
<div class='text'>{''.join(pieces)}</div>"""
    (out_dir / f"{sample_id}_text_ig.html").write_text(document, encoding="utf-8")

    top = pd.DataFrame(rows).assign(abs_score=lambda frame: frame["score"].abs()).nlargest(H.IG_TOP_TOKENS, "abs_score")
    if not top.empty:
        top = top.sort_values("score")
        fig, ax = plt.subplots(figsize=(8.0, max(4.0, 0.30 * len(top))))
        ax.barh(top["text"], top["score"])
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Normalised IG attribution")
        ax.set_title("Top text token attributions")
        fig.tight_layout()
        fig.savefig(out_dir / f"{sample_id}_text_ig_top_tokens.png", dpi=H.FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)


def _save_token_region(model_output, tokenizer, input_ids: torch.Tensor, attention_mask: torch.Tensor, image: np.ndarray, out_dir: Path, sample_id: str) -> None:
    weights = model_output.cross_attention_weights
    if weights is None or weights.ndim != 4:
        return
    matrix = weights.mean(dim=1).squeeze(0).detach().cpu().numpy()  # [text, region]
    ids = input_ids.squeeze(0).detach().cpu().tolist()
    mask = attention_mask.squeeze(0).detach().cpu().numpy().astype(bool)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    valid_indices = [index for index, keep in enumerate(mask) if keep and index < matrix.shape[0]]
    valid_indices = valid_indices[: min(40, len(valid_indices))]
    if not valid_indices:
        return
    shown = matrix[valid_indices]
    shown_tokens = [tokens[index] for index in valid_indices]
    fig, ax = plt.subplots(figsize=(10.0, max(5.0, len(shown_tokens) * 0.24)))
    heat = ax.imshow(shown, aspect="auto", cmap="viridis")
    fig.colorbar(heat, ax=ax, label="Attention weight")
    ax.set_yticks(range(len(shown_tokens)), shown_tokens)
    ax.set_xlabel("Image region token")
    ax.set_ylabel("Text token")
    ax.set_title("Token–region cross-attention")
    fig.tight_layout()
    fig.savefig(out_dir / f"{sample_id}_token_region_matrix.png", dpi=H.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

    region_count = matrix.shape[1]
    side = int(round(np.sqrt(region_count)))
    if side * side != region_count:
        return
    token_scores = shown.max(axis=1)
    top_rows = np.argsort(-token_scores)[: min(5, len(token_scores))]
    records = []
    for rank, row_index in enumerate(top_rows, start=1):
        token = shown_tokens[row_index]
        region_map = shown[row_index].reshape(side, side)
        region_map = np.asarray(Image.fromarray((region_map / (region_map.max() + 1e-12) * 255).astype(np.uint8)).resize((H.IMAGE_SIZE, H.IMAGE_SIZE))) / 255.0
        safe_token = str(token).replace("/", "_")
        _save_overlay(image, region_map, out_dir / f"{sample_id}_rank{rank}_{safe_token}.png", f"Token: {token}")
        records.append({"rank": rank, "token": token, "score": float(token_scores[row_index])})
    pd.DataFrame(records).to_csv(out_dir / f"{sample_id}_top_tokens.csv", index=False, encoding="utf-8-sig")


def _select_cases(predictions: pd.DataFrame, max_cases: int) -> pd.DataFrame:
    table = predictions.copy()
    table["group"] = np.select(
        [
            (table.label == 1) & (table.prediction == 1),
            (table.label == 0) & (table.prediction == 0),
            (table.label == 0) & (table.prediction == 1),
            (table.label == 1) & (table.prediction == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="other",
    )
    per_group = max(1, max_cases // 4) if max_cases > 0 else len(table)
    selected = []
    for group in ["TP", "TN", "FP", "FN"]:
        subset = table[table.group == group].copy()
        if group in {"TP", "TN"} and not subset.empty:
            median = subset.probability.median()
            subset["rank_value"] = (subset.probability - median).abs()
            subset = subset.sort_values("rank_value")
        else:
            subset = subset.assign(rank_value=(subset.probability - subset.label).abs()).sort_values("rank_value", ascending=False)
        selected.append(subset.head(per_group))
    result = pd.concat(selected, ignore_index=True) if selected else table.head(0)
    return result.head(max_cases) if max_cases > 0 else result


def _representative_fold(candidate_dir: Path) -> int:
    table = pd.read_csv(candidate_dir / "summary" / "fold_metrics.csv")
    return int(table.sort_values("val_auc", ascending=False).iloc[0]["fold"])


def generate_explanations(
    spec: ModelSpec,
    candidate_dir: str | Path,
    manifest: pd.DataFrame,
    splits: pd.DataFrame,
    output_dir: str | Path,
    max_cases: int,
) -> None:
    candidate_dir = Path(candidate_dir)
    output_dir = ensure_dir(output_dir)
    fold = _representative_fold(candidate_dir)
    fold_dir = candidate_dir / f"fold_{fold}"
    predictions_path = fold_dir / "test_predictions.csv"
    if not predictions_path.exists():
        return
    predictions = pd.read_csv(predictions_path)
    plot_probability_distribution(predictions, output_dir / "prediction_probability_distribution.png", "Prediction probability distribution")
    plot_gate_distribution(predictions, output_dir / "gate_weight_distribution.png")
    selected = _select_cases(predictions, max_cases)
    test_ids = set(splits[splits.split == "test"].sample_id.astype(str))
    test_frame = manifest[manifest.sample_id.astype(str).isin(test_ids)].copy()
    row_map = {str(row.sample_id): row for _, row in test_frame.iterrows()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = create_tokenizer(spec.text_model_path or "") if spec.task in {"text", "multimodal"} else None
    dataset = ExperimentDataset(test_frame, task=spec.task, tokenizer=tokenizer, train=False)
    index_map = {str(dataset.frame.iloc[index]["sample_id"]): index for index in range(len(dataset))}
    model = build_model(spec).to(device)
    payload = torch.load(fold_dir / "best.pth", map_location=device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    gradcam = None
    if spec.task in {"image", "multimodal"}:
        gradcam = GradCAM(model, model.target_layer)
    for _, prediction in selected.iterrows():
        sample_id = str(prediction.sample_id)
        if sample_id not in index_map:
            continue
        item = dataset[index_map[sample_id]]
        batch = _tensor_batch(item, device)
        image = _original_image(item["image_path"]) if spec.task in {"image", "multimodal"} else None
        if gradcam is not None:
            cam = gradcam(batch, int(prediction.prediction))
            _save_overlay(image, cam, ensure_dir(output_dir / "gradcam") / f"{sample_id}.png", f"Grad-CAM: {sample_id}")
        with torch.no_grad():
            model_output = model(
                image=batch.get("image"),
                input_ids=batch.get("input_ids"),
                attention_mask=batch.get("attention_mask"),
            )
        if tokenizer is not None:
            scores = _integrated_gradients_text(model, batch, H.IG_STEPS)
            _save_text_ig(
                tokenizer,
                item["text"],
                scores,
                ensure_dir(output_dir / "text_ig"),
                sample_id,
                prediction.to_dict(),
            )
        if spec.fusion_mode == "token_region_cross_attention" and image is not None:
            _save_token_region(
                model_output,
                tokenizer,
                batch["input_ids"],
                batch["attention_mask"],
                image,
                ensure_dir(output_dir / "token_region_cross_attention"),
                sample_id,
            )
    if gradcam is not None:
        gradcam.close()
