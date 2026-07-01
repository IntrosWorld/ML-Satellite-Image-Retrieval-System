from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SatelliteRecord:
    image_path: Path
    modality: str
    scene_id: str
    labels: tuple[str, ...]
    mask_path: Path | None = None


def read_manifest(path: str | Path) -> list[SatelliteRecord]:
    manifest_path = Path(path)
    records: list[SatelliteRecord] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mask_value = row.get("mask_path") or ""
            labels = tuple(label.strip() for label in row.get("labels", "").split("|") if label.strip())
            records.append(
                SatelliteRecord(
                    image_path=(manifest_path.parent / row["image_path"]).resolve(),
                    modality=row["modality"],
                    scene_id=row.get("scene_id", ""),
                    labels=labels,
                    mask_path=(manifest_path.parent / mask_value).resolve() if mask_value else None,
                )
            )
    return records


class SatelliteManifestDataset:
    """Small dependency-light dataset wrapper.

    It intentionally avoids inheriting from torch Dataset so importing this module does
    not require torch. PyTorch training code can wrap it directly.
    """

    def __init__(self, manifest: str | Path, transform: Callable | None = None):
        self.records = read_manifest(manifest)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        mask = np.load(record.mask_path) if record.mask_path else None
        return {
            "image": image,
            "modality": record.modality,
            "scene_id": record.scene_id,
            "labels": record.labels,
            "mask": mask,
            "image_path": str(record.image_path),
        }

