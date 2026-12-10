from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from configs import base_hparams as H
from .datasets import create_loader, create_tokenizer
from .losses import build_loss
from .metrics import aggregate_fold_metrics, binary_metrics
from .models.model import build_model
from .types import ModelOutput, ModelSpec
from .utils import ensure_dir, load_matching_state, save_json, seed_everything
from .visualization import (
    plot_ce_curve,
    plot_confusion,
    plot_fold_roc,
    plot_pr_curve,
    plot_roc_curve,
)


def _task_name(spec: ModelSpec) -> str:
    return "multimodal" if spec.task == "multimodal" else spec.task


def _move_batch(batch: Dict, device: torch.device) -> Dict:
    result = {}
    for key, value in batch.items():
        result[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return result


def _forward(model, batch: Dict) -> ModelOutput:
    return model(
        image=batch.get("image"),
        input_ids=batch.get("input_ids"),
        attention_mask=batch.get("attention_mask"),
    )


def build_optimizer(model: torch.nn.Module, criterion: torch.nn.Module) -> AdamW:
    groups: Dict[float, list] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "text_encoder.bert" in name:
            lr = H.BERT_LR
        elif "image_encoder.features" in name:
            lr = H.IMAGE_BACKBONE_LR
        elif ".fusion." in name or name.startswith("fusion."):
            lr = H.FUSION_LR
        elif ".classifier." in name or name.startswith("classifier."):
            lr = H.CLASSIFIER_LR
        else:
            lr = H.PROJECTION_LR
        groups.setdefault(lr, []).append(parameter)
    return AdamW(
        [{"params": parameters, "lr": lr} for lr, parameters in groups.items()],
        weight_decay=H.WEIGHT_DECAY,
    )


def _epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    loader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    scaler,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    criterion.train(training)
    totals: Dict[str, float] = {}
    count = 0
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        labels = batch["label"]
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=H.USE_AMP and device.type == "cuda"):
            output = _forward(model, batch)
            loss_result = criterion(output, labels)
        if training:
            scaler.scale(loss_result.total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()), H.MAX_GRAD_NORM
            )
            scaler.step(optimizer)
            scaler.update()
        batch_size = labels.shape[0]
        count += batch_size
        values = {
            "total": loss_result.total_loss,
            "ce": loss_result.ce_loss,
            "focal": loss_result.focal_loss,
            **loss_result.components,
        }
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().cpu()) * batch_size
    return {key: value / max(count, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate_loader(model, criterion, loader, device: torch.device):
    model.eval()
    criterion.eval()
    labels_all: List[int] = []
    probabilities_all: List[float] = []
    sample_ids: List[str] = []
    source_all: List[str] = []
    pregnancy_all: List[int] = []
    feature_store: Dict[str, list] = {
        "fused": [], "image_before": [], "image_after": [], "text": []
    }
    gate_text_weights: List[float] = []
    losses: Dict[str, float] = {}
    count = 0
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        labels = batch["label"]
        output = _forward(model, batch)
        loss_result = criterion(output, labels)
        probabilities = torch.softmax(output.logits, dim=1)[:, 1]
        batch_size = labels.shape[0]
        count += batch_size
        values = {
            "total": loss_result.total_loss,
            "ce": loss_result.ce_loss,
            "focal": loss_result.focal_loss,
            **loss_result.components,
        }
        for key, value in values.items():
            losses[key] = losses.get(key, 0.0) + float(value.detach().cpu()) * batch_size
        labels_all.extend(labels.detach().cpu().tolist())
        probabilities_all.extend(probabilities.detach().cpu().tolist())
        sample_ids.extend(list(raw_batch["sample_id"]))
        source_all.extend(list(raw_batch["source"]))
        pregnancy_all.extend([int(value) for value in raw_batch["pregnancy"]])
        if output.gate_weights is not None:
            gate_text_weights.extend(output.gate_weights.detach().mean(dim=1).cpu().tolist())
        for key, tensor in [
            ("fused", output.fused_feature),
            ("image_before", output.image_feature_before_attention),
            ("image_after", output.image_feature_after_attention),
            ("text", output.text_feature),
        ]:
            if tensor is not None:
                feature_store[key].append(tensor.detach().cpu().numpy())
    metrics = binary_metrics(labels_all, probabilities_all)
    predictions = pd.DataFrame({
        "sample_id": sample_ids,
        "label": labels_all,
        "probability": probabilities_all,
        "prediction": (np.asarray(probabilities_all) >= 0.5).astype(int),
        "source": source_all,
        "pregnancy": pregnancy_all,
    })
    if gate_text_weights:
        predictions["text_gate_weight"] = gate_text_weights
        predictions["image_gate_weight"] = 1.0 - predictions["text_gate_weight"]
    features = {
        key: np.concatenate(values, axis=0) if values else np.empty((len(labels_all), 0))
        for key, values in feature_store.items()
    }
    average_losses = {key: value / max(count, 1) for key, value in losses.items()}
    return metrics, predictions, features, average_losses


def _frames_for_fold(manifest: pd.DataFrame, splits: pd.DataFrame, fold: int):
    merged = manifest.merge(splits[["sample_id", "split", "fold"]], on="sample_id", how="inner")
    train = merged[(merged["split"] == "trainval") & (merged["fold"] != fold)].copy()
    val = merged[(merged["split"] == "trainval") & (merged["fold"] == fold)].copy()
    test = merged[merged["split"] == "test"].copy()
    return train, val, test


def _load_initialisation(model, paths: Sequence[str | Path]) -> None:
    """Load fold-matched previous-stage weights without importing unimodal heads.

    Unimodal checkpoints contribute only their encoder branch. Multimodal
    checkpoints contribute every matching tensor, while newly added attention
    and loss-specific parameters remain freshly initialised.
    """
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        payload = torch.load(path, map_location="cpu")
        state = payload.get("model_state", payload)
        source_task = str(payload.get("spec", {}).get("task", ""))
        if source_task == "image":
            state = {key: value for key, value in state.items() if key.startswith("image_encoder.")}
        elif source_task == "text":
            state = {key: value for key, value in state.items() if key.startswith("text_encoder.")}
        target = model.state_dict()
        matched = {key: value for key, value in state.items() if key in target and target[key].shape == value.shape}
        model.load_state_dict(matched, strict=False)


def train_fold(
    spec: ModelSpec,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    fold_dir: Path,
    fold: int,
    evaluate_test: bool,
    init_paths: Sequence[str | Path] = (),
) -> Dict:
    seed_everything(H.SEED + fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = None
    if spec.task in {"text", "multimodal"}:
        tokenizer = create_tokenizer(spec.text_model_path or "")
    train_loader = create_loader(train_frame, _task_name(spec), tokenizer, train=True)
    val_loader = create_loader(val_frame, _task_name(spec), tokenizer, train=False)
    test_loader = create_loader(test_frame, _task_name(spec), tokenizer, train=False)

    model = build_model(spec).to(device)
    criterion = build_loss(spec).to(device)
    _load_initialisation(model, init_paths)
    optimizer = build_optimizer(model, criterion)
    scheduler = None
    if H.USE_COSINE_SCHEDULER:
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=H.COSINE_T_MAX or H.EPOCHS,
            eta_min=H.COSINE_ETA_MIN,
        )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=H.USE_AMP and device.type == "cuda")
    except (TypeError, AttributeError):  # PyTorch 2.1 compatibility
        scaler = torch.cuda.amp.GradScaler(enabled=H.USE_AMP and device.type == "cuda")

    fold_dir = ensure_dir(fold_dir)
    best_path = fold_dir / "best.pth"
    history_rows = []
    best_val_ce = float("inf")
    patience_count = 0
    for epoch in range(1, H.EPOCHS + 1):
        train_losses = _epoch(model, criterion, train_loader, device, optimizer, scaler)
        val_losses = _epoch(model, criterion, val_loader, device, None, scaler)
        row = {
            "epoch": epoch,
            "train_total": train_losses.get("total", np.nan),
            "val_total": val_losses.get("total", np.nan),
            "train_ce": train_losses.get("ce", np.nan),
            "val_ce": val_losses.get("ce", np.nan),
        }
        for key in sorted(set(train_losses) | set(val_losses)):
            if key in {"total", "ce"}:
                continue
            row[f"train_{key}"] = train_losses.get(key, np.nan)
            row[f"val_{key}"] = val_losses.get(key, np.nan)
        history_rows.append(row)
        if scheduler is not None:
            scheduler.step()
        current_val_ce = float(val_losses.get("ce", float("inf")))
        if current_val_ce < best_val_ce:
            best_val_ce = current_val_ce
            patience_count = 0
            torch.save({
                "model_state": model.state_dict(),
                "criterion_state": criterion.state_dict(),
                "spec": spec.to_dict(),
                "fold": fold,
                "epoch": epoch,
                "val_ce": best_val_ce,
            }, best_path)
        else:
            patience_count += 1
            if patience_count >= H.PATIENCE:
                break

    history = pd.DataFrame(history_rows)
    history.to_csv(fold_dir / "train_history.csv", index=False, encoding="utf-8-sig")
    figures = ensure_dir(fold_dir / "figures")
    plot_ce_curve(history, figures / "ce_curve.png")

    payload = torch.load(best_path, map_location=device)
    model.load_state_dict(payload["model_state"])
    criterion.load_state_dict(payload["criterion_state"], strict=False)
    val_metrics, val_predictions, val_features, _ = evaluate_loader(model, criterion, val_loader, device)
    val_predictions.to_csv(fold_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(fold_dir / "val_features.npz", **val_features, labels=val_predictions["label"].to_numpy())
    save_json(val_metrics, fold_dir / "val_metrics.json")
    plot_roc_curve(val_predictions["label"], val_predictions["probability"], figures / "val_roc_curve.png", "Validation ROC")
    plot_pr_curve(val_predictions["label"], val_predictions["probability"], figures / "val_pr_curve.png", "Validation PR")
    plot_confusion(val_predictions["label"], val_predictions["probability"], figures / "val_confusion_matrix_count.png", False, "Validation confusion matrix")
    plot_confusion(val_predictions["label"], val_predictions["probability"], figures / "val_confusion_matrix_normalized.png", True, "Validation confusion matrix (normalised)")

    test_metrics = None
    if evaluate_test:
        test_metrics, test_predictions, test_features, _ = evaluate_loader(model, criterion, test_loader, device)
        test_predictions.to_csv(fold_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
        np.savez_compressed(fold_dir / "test_features.npz", **test_features, labels=test_predictions["label"].to_numpy())
        save_json(test_metrics, fold_dir / "test_metrics.json")
        plot_roc_curve(test_predictions["label"], test_predictions["probability"], figures / "test_roc_curve.png", "Test ROC")
        plot_pr_curve(test_predictions["label"], test_predictions["probability"], figures / "test_pr_curve.png", "Test PR")
        plot_confusion(test_predictions["label"], test_predictions["probability"], figures / "test_confusion_matrix_count.png", False, "Test confusion matrix")
        plot_confusion(test_predictions["label"], test_predictions["probability"], figures / "test_confusion_matrix_normalized.png", True, "Test confusion matrix (normalised)")

    row = {"fold": fold, **{f"val_{key}": value for key, value in val_metrics.items()}}
    if test_metrics is not None:
        row.update({f"test_{key}": value for key, value in test_metrics.items()})
    save_json(row, fold_dir / "metrics.json")
    return row


def summarise_candidate(candidate_dir: Path, spec: ModelSpec, fold_rows: List[Dict]) -> Dict:
    table = pd.DataFrame(fold_rows)
    summary_dir = ensure_dir(candidate_dir / "summary")
    table.to_csv(summary_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    summary: Dict = {"code": spec.code, "spec": spec.to_dict()}
    for split in ("val", "test"):
        split_rows = []
        columns = [column for column in table.columns if column.startswith(f"{split}_")]
        if not columns:
            continue
        for _, row in table.iterrows():
            split_rows.append({column[len(split) + 1:]: row[column] for column in columns})
        aggregate = aggregate_fold_metrics(split_rows)
        summary.update({f"{split}_{key}": value for key, value in aggregate.items()})
        predictions = []
        for fold in range(1, H.N_SPLITS + 1):
            path = candidate_dir / f"fold_{fold}" / f"{split}_predictions.csv"
            if path.exists():
                predictions.append(pd.read_csv(path))
        if predictions:
            plot_fold_roc(predictions, summary_dir / f"{split}_roc_all_folds.png", f"{split.title()} ROC across folds")
    save_json(summary, candidate_dir / "candidate_summary.json")
    pd.DataFrame([summary]).to_csv(summary_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    return summary


def run_candidate_cv(
    spec: ModelSpec,
    manifest: pd.DataFrame,
    splits: pd.DataFrame,
    candidate_dir: str | Path,
    evaluate_test: bool,
    init_paths_by_fold: Optional[Dict[int, Sequence[str | Path]]] = None,
    resume: bool = True,
) -> Dict:
    candidate_dir = ensure_dir(candidate_dir)
    summary_path = candidate_dir / "candidate_summary.json"
    if summary_path.exists() and resume:
        import json
        return json.loads(summary_path.read_text(encoding="utf-8"))
    fold_rows = []
    for fold in range(1, H.N_SPLITS + 1):
        fold_dir = candidate_dir / f"fold_{fold}"
        metrics_path = fold_dir / "metrics.json"
        if metrics_path.exists() and resume:
            import json
            fold_rows.append(json.loads(metrics_path.read_text(encoding="utf-8")))
            continue
        train_frame, val_frame, test_frame = _frames_for_fold(manifest, splits, fold)
        fold_rows.append(train_fold(
            spec,
            train_frame,
            val_frame,
            test_frame,
            fold_dir,
            fold,
            evaluate_test=evaluate_test,
            init_paths=(init_paths_by_fold or {}).get(fold, ()),
        ))
    return summarise_candidate(candidate_dir, spec, fold_rows)


def evaluate_candidate_test(
    spec: ModelSpec,
    manifest: pd.DataFrame,
    splits: pd.DataFrame,
    candidate_dir: str | Path,
) -> Dict:
    candidate_dir = Path(candidate_dir)
    fold_rows = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = create_tokenizer(spec.text_model_path or "") if spec.task in {"text", "multimodal"} else None
    for fold in range(1, H.N_SPLITS + 1):
        fold_dir = candidate_dir / f"fold_{fold}"
        train_frame, val_frame, test_frame = _frames_for_fold(manifest, splits, fold)
        test_loader = create_loader(test_frame, _task_name(spec), tokenizer, train=False)
        model = build_model(spec).to(device)
        criterion = build_loss(spec).to(device)
        payload = torch.load(fold_dir / "best.pth", map_location=device)
        model.load_state_dict(payload["model_state"])
        criterion.load_state_dict(payload.get("criterion_state", {}), strict=False)
        metrics, predictions, features, _ = evaluate_loader(model, criterion, test_loader, device)
        predictions.to_csv(fold_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
        np.savez_compressed(fold_dir / "test_features.npz", **features, labels=predictions["label"].to_numpy())
        save_json(metrics, fold_dir / "test_metrics.json")
        figures = ensure_dir(fold_dir / "figures")
        plot_roc_curve(predictions["label"], predictions["probability"], figures / "test_roc_curve.png", "Test ROC")
        plot_pr_curve(predictions["label"], predictions["probability"], figures / "test_pr_curve.png", "Test PR")
        plot_confusion(predictions["label"], predictions["probability"], figures / "test_confusion_matrix_count.png", False, "Test confusion matrix")
        plot_confusion(predictions["label"], predictions["probability"], figures / "test_confusion_matrix_normalized.png", True, "Test confusion matrix (normalised)")
        metrics_file = fold_dir / "metrics.json"
        existing = {}
        if metrics_file.exists():
            import json
            existing = json.loads(metrics_file.read_text(encoding="utf-8"))
        existing.update({f"test_{key}": value for key, value in metrics.items()})
        existing["fold"] = fold
        save_json(existing, metrics_file)
        fold_rows.append(existing)
    return summarise_candidate(candidate_dir, spec, fold_rows)
