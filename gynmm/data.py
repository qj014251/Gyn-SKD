from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from configs import base_hparams as H
from configs import experiment as E
from .utils import ensure_dir, save_json


class DataValidationError(ValueError):
    pass


def _normalise_value(value) -> str:
    return str(value).strip() if not pd.isna(value) else ""


def _detect_header_row(path: Path, id_column: str, max_rows: int = 12) -> int:
    preview = pd.read_excel(path, header=None, nrows=max_rows)
    for row_index in range(len(preview)):
        values = {_normalise_value(value) for value in preview.iloc[row_index].tolist()}
        if id_column in values:
            return row_index
    raise DataValidationError(f"前 {max_rows} 行中未找到表头列 {id_column!r}。")


def read_excel_table() -> pd.DataFrame:
    path = Path(E.EXCEL_PATH).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Excel 不存在：{path}")
    header = E.EXCEL_HEADER_ROW
    if header is None:
        header = _detect_header_row(path, E.ID_COLUMN)
    frame = pd.read_excel(path, header=int(header))
    required = [E.ID_COLUMN, E.TEXT_COLUMN, E.LABEL_COLUMN, E.PREGNANCY_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataValidationError(f"Excel 缺少列：{missing}；现有列：{frame.columns.tolist()}")
    if E.DIAGNOSIS_COLUMN not in frame.columns:
        frame[E.DIAGNOSIS_COLUMN] = ""
    return frame


def scan_images() -> Tuple[Dict[str, str], Dict[str, list[str]]]:
    root = Path(E.IMAGE_ROOT).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"图像目录不存在：{root}")
    pattern = re.compile(E.IMAGE_ID_REGEX, re.IGNORECASE)
    iterator: Iterable[Path] = root.rglob("*") if E.RECURSIVE_IMAGE_SCAN else root.glob("*")
    matches: Dict[str, list[str]] = {}
    for path in iterator:
        if not path.is_file() or path.suffix.lower() not in E.IMAGE_EXTENSIONS:
            continue
        match = pattern.match(path.stem.upper())
        if not match:
            continue
        sample_id = match.group(1).upper()
        matches.setdefault(sample_id, []).append(str(path.resolve()))
    unique = {sample_id: paths[0] for sample_id, paths in matches.items() if len(paths) == 1}
    duplicates = {sample_id: paths for sample_id, paths in matches.items() if len(paths) > 1}
    return unique, duplicates


def _source_from_id(sample_id: str) -> str:
    sample_id = sample_id.upper()
    if sample_id.startswith("SFY"):
        return "SFY"
    if sample_id.startswith("Z"):
        return "Z"
    raise DataValidationError(f"无法从 ID 判断来源：{sample_id}")


def prepare_manifest(force: bool = False) -> Path:
    output_dir = ensure_dir(Path(E.OUTPUT_ROOT) / "data")
    audit_dir = ensure_dir(output_dir / "audit")
    manifest_path = output_dir / "manifest.csv"
    if manifest_path.exists() and not force:
        return manifest_path

    frame = read_excel_table().copy()
    frame[E.ID_COLUMN] = frame[E.ID_COLUMN].map(_normalise_value).str.upper()
    frame[E.TEXT_COLUMN] = frame[E.TEXT_COLUMN].map(_normalise_value)
    frame[E.LABEL_COLUMN] = frame[E.LABEL_COLUMN].map(_normalise_value)
    frame[E.PREGNANCY_COLUMN] = frame[E.PREGNANCY_COLUMN].map(_normalise_value)
    frame[E.DIAGNOSIS_COLUMN] = frame[E.DIAGNOSIS_COLUMN].map(_normalise_value)

    duplicate_ids = frame[frame[E.ID_COLUMN].duplicated(keep=False)]
    duplicate_ids.to_csv(audit_dir / "duplicate_excel_ids.csv", index=False, encoding="utf-8-sig")

    invalid_label = frame[~frame[E.LABEL_COLUMN].isin(E.LABEL_MAPPING)]
    invalid_pregnancy = frame[~frame[E.PREGNANCY_COLUMN].isin(E.PREGNANCY_MAPPING)]
    empty_text = frame[frame[E.TEXT_COLUMN].eq("")]
    invalid_label.to_csv(audit_dir / "invalid_labels.csv", index=False, encoding="utf-8-sig")
    invalid_pregnancy.to_csv(audit_dir / "invalid_pregnancy.csv", index=False, encoding="utf-8-sig")
    empty_text.to_csv(audit_dir / "empty_text.csv", index=False, encoding="utf-8-sig")

    images, duplicate_images = scan_images()
    duplicate_rows = [
        {"sample_id": sample_id, "image_path": path}
        for sample_id, paths in duplicate_images.items()
        for path in paths
    ]
    pd.DataFrame(duplicate_rows, columns=["sample_id", "image_path"]).to_csv(
        audit_dir / "duplicate_images.csv", index=False, encoding="utf-8-sig"
    )

    frame["image_path"] = frame[E.ID_COLUMN].map(images).fillna("")
    missing_images = frame[frame["image_path"].eq("")]
    missing_images.to_csv(audit_dir / "missing_images.csv", index=False, encoding="utf-8-sig")
    excel_ids = set(frame[E.ID_COLUMN])
    image_without_excel = [
        {"sample_id": sample_id, "image_path": path}
        for sample_id, path in images.items()
        if sample_id not in excel_ids
    ]
    pd.DataFrame(image_without_excel, columns=["sample_id", "image_path"]).to_csv(
        audit_dir / "images_without_excel.csv", index=False, encoding="utf-8-sig"
    )

    positive_phrase = "脾肾两虚证"
    leakage = frame[frame[E.TEXT_COLUMN].str.contains(positive_phrase, regex=False, na=False)]
    leakage.to_csv(audit_dir / "text_label_leakage.csv", index=False, encoding="utf-8-sig")

    errors = {
        "duplicate_excel_ids": len(duplicate_ids),
        "invalid_labels": len(invalid_label),
        "invalid_pregnancy": len(invalid_pregnancy),
        "empty_text": len(empty_text),
        "duplicate_image_ids": len(duplicate_images),
        "missing_images": len(missing_images),
    }
    save_json(errors, audit_dir / "audit_summary.json")
    if any(errors.values()):
        raise DataValidationError(
            "数据审核未通过。请查看 outputs/data/audit/；问题统计：" + str(errors)
        )

    manifest = pd.DataFrame({
        "sample_id": frame[E.ID_COLUMN],
        "image_path": frame["image_path"],
        "text": frame[E.TEXT_COLUMN],
        "diagnosis": frame[E.DIAGNOSIS_COLUMN],
        "label": frame[E.LABEL_COLUMN].map(E.LABEL_MAPPING).astype(int),
        "pregnancy": frame[E.PREGNANCY_COLUMN].map(E.PREGNANCY_MAPPING).astype(int),
    })
    manifest["source"] = manifest["sample_id"].map(_source_from_id)
    manifest["stratify_key"] = (
        manifest["label"].astype(str)
        + "_" + manifest["source"].astype(str)
        + "_" + manifest["pregnancy"].astype(str)
    )
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    distribution = manifest.groupby(["source", "label", "pregnancy"]).size().reset_index(name="count")
    distribution.to_csv(output_dir / "data_distribution.csv", index=False, encoding="utf-8-sig")
    return manifest_path


def prepare_splits(force: bool = False) -> Path:
    output_dir = ensure_dir(Path(E.OUTPUT_ROOT) / "data")
    split_path = output_dir / "split_assignments.csv"
    if split_path.exists() and not force:
        return split_path
    manifest_path = prepare_manifest(force=False)
    frame = pd.read_csv(manifest_path)
    counts = frame["stratify_key"].value_counts()
    if counts.min() < max(2, H.N_SPLITS):
        raise DataValidationError(
            "标签×来源×妊娠状态的最小组合数不足以进行指定五折分层：\n"
            + counts.to_string()
        )
    indices = np.arange(len(frame))
    trainval_idx, test_idx = train_test_split(
        indices,
        test_size=H.TEST_SIZE,
        random_state=H.SEED,
        stratify=frame["stratify_key"],
    )
    trainval = frame.iloc[trainval_idx].reset_index().rename(columns={"index": "original_index"})
    if trainval["stratify_key"].value_counts().min() < H.N_SPLITS:
        raise DataValidationError("训练验证集中的某个联合分层组合不足五例。")
    splitter = StratifiedKFold(n_splits=H.N_SPLITS, shuffle=True, random_state=H.SEED)
    fold_map: Dict[int, int] = {}
    for fold, (_, val_local) in enumerate(splitter.split(trainval, trainval["stratify_key"]), start=1):
        for local_index in val_local:
            fold_map[int(trainval.iloc[local_index]["original_index"])] = fold
    rows = []
    test_set = set(int(index) for index in test_idx)
    for index, row in frame.iterrows():
        if index in test_set:
            split, fold = "test", 0
        else:
            split, fold = "trainval", fold_map[int(index)]
        rows.append({
            "sample_id": row["sample_id"],
            "split": split,
            "fold": fold,
            "label": int(row["label"]),
            "source": row["source"],
            "pregnancy": int(row["pregnancy"]),
        })
    assignments = pd.DataFrame(rows)
    assignments.to_csv(split_path, index=False, encoding="utf-8-sig")
    distribution = assignments.groupby(["split", "fold", "source", "label", "pregnancy"]).size().reset_index(name="count")
    distribution.to_csv(output_dir / "split_distribution.csv", index=False, encoding="utf-8-sig")
    save_json({"seed": H.SEED, "test_size": H.TEST_SIZE, "n_splits": H.N_SPLITS}, output_dir / "split_info.json")
    return split_path


def load_manifest_and_splits() -> Tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(prepare_manifest(force=False))
    splits = pd.read_csv(prepare_splits(force=False))
    return manifest, splits
