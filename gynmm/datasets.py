from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoTokenizer

from configs import base_hparams as H


def build_image_transform(train: bool):
    items = [transforms.Resize((H.IMAGE_SIZE, H.IMAGE_SIZE))]
    if train:
        items.extend([
            transforms.RandomHorizontalFlip(p=H.TRAIN_HORIZONTAL_FLIP),
            transforms.RandomRotation(degrees=H.TRAIN_ROTATION_DEGREES),
        ])
    items.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=H.IMAGE_MEAN, std=H.IMAGE_STD),
    ])
    return transforms.Compose(items)


class ExperimentDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        task: str,
        tokenizer=None,
        train: bool = False,
    ):
        self.frame = frame.reset_index(drop=True)
        self.task = task
        self.tokenizer = tokenizer
        self.image_transform = build_image_transform(train=train)
        if task in {"text", "multimodal"} and tokenizer is None:
            raise ValueError("Text and multimodal datasets require a tokenizer.")

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> Dict:
        row = self.frame.iloc[index]
        item = {
            "sample_id": str(row["sample_id"]),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "text": str(row["text"]),
            "image_path": str(row["image_path"]),
            "source": str(row["source"]),
            "pregnancy": int(row["pregnancy"]),
        }
        if self.task in {"image", "multimodal"}:
            image = Image.open(row["image_path"]).convert("RGB")
            item["image"] = self.image_transform(image)
        if self.task in {"text", "multimodal"}:
            encoded = self.tokenizer(
                str(row["text"]),
                max_length=H.TEXT_MAX_LENGTH,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
                return_offsets_mapping=False,
            )
            item["input_ids"] = encoded["input_ids"].squeeze(0)
            item["attention_mask"] = encoded["attention_mask"].squeeze(0)
        return item


def create_tokenizer(model_path: str):
    return AutoTokenizer.from_pretrained(model_path, use_fast=True)


def create_loader(
    frame: pd.DataFrame,
    task: str,
    tokenizer=None,
    train: bool = False,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    dataset = ExperimentDataset(frame, task=task, tokenizer=tokenizer, train=train)
    return DataLoader(
        dataset,
        batch_size=H.BATCH_SIZE,
        shuffle=train if shuffle is None else shuffle,
        num_workers=H.NUM_WORKERS,
        pin_memory=H.PIN_MEMORY and torch.cuda.is_available(),
        drop_last=False,
    )
