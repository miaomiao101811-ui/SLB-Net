"""Datasets and data loaders for image-text retrieval experiments."""

from __future__ import annotations

import random
import warnings
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import open_clip
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


@lru_cache(maxsize=None)
def _open_clip_transforms(model_name: str, pretrained: Optional[str]):
    # OpenCLIP currently constructs a model to expose its preprocessing transforms.
    # Cache the result so train/validation/test datasets do this only once per setup.
    _, train_transform, eval_transform = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    return train_transform, eval_transform


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or "splits" not in manifest:
        raise ValueError(f"Invalid dataset manifest: {path}")
    return manifest


class PrecompDataset(Dataset):
    """Caption-level dataset backed by text manifests and image/XML directories."""

    def __init__(self, data_split: str, opt: Mapping[str, Any]):
        dataset_opt = opt["dataset"]
        self.data_split = data_split
        manifest_path = dataset_opt.get("manifest_path")
        if manifest_path is None:
            manifest_path = f"splits/{dataset_opt['datatype']}.json"
        self.manifest_path = Path(manifest_path).expanduser()
        self.image_path = Path(dataset_opt["image_path"]).expanduser()
        self.xml_path = Path(
            dataset_opt.get("xml_path", self.manifest_path.parent / "xml")
        ).expanduser()
        manifest = _read_json(self.manifest_path)
        self.captions_per_image = int(
            dataset_opt.get("captions_per_image", manifest.get("captions_per_image", 5))
        )
        self.strict_annotations = bool(dataset_opt.get("strict_annotations", True))
        self.allow_corrupt_images = bool(dataset_opt.get("allow_corrupt_images", False))
        self.allow_incomplete_annotations = bool(
            dataset_opt.get("allow_incomplete_annotations", False)
        )
        self.warn_incomplete_annotations = bool(
            dataset_opt.get("warn_incomplete_annotations", False)
        )
        self._warned_incomplete_annotations = set()
        self._box_cache: dict[str, tuple[tuple[float, ...], ...]] = {}

        if self.captions_per_image <= 0:
            raise ValueError("dataset.captions_per_image must be positive")

        print(f"[{data_split}] Loading {self.manifest_path}")
        split_entries = manifest.get("splits", {}).get(data_split)
        if not split_entries:
            raise ValueError(f"Split '{data_split}' not found in {self.manifest_path}")

        self.samples: list[tuple[str, str, int, int]] = []
        for image_index, entry in enumerate(split_entries):
            image_name = str(entry["image"])
            captions = entry.get("captions")
            if not isinstance(captions, list) or not captions:
                raise ValueError(
                    f"Entry {image_index} in split '{data_split}' has no captions"
                )
            if len(captions) != self.captions_per_image:
                raise ValueError(
                    f"Entry {image_index} in split '{data_split}' has "
                    f"{len(captions)} captions; expected {self.captions_per_image}"
                )
            for box_index, caption in enumerate(captions):
                self.samples.append((image_name, str(caption), box_index, image_index))

        self.length = len(self.samples)

        model_opt = opt.get("model", {})
        model_name = str(
            dataset_opt.get("open_clip_model", model_opt.get("open_clip_model", "ViT-B-32"))
        )
        # We only need preprocessing here, so avoid loading weights unless explicitly requested.
        pretrained = dataset_opt.get("open_clip_pretrained")
        self.tokenizer = open_clip.get_tokenizer(model_name)
        train_transform, eval_transform = _open_clip_transforms(model_name, pretrained)

        # RandomResizedCrop changes box geometry. It is opt-in until boxes are
        # transformed alongside images; the evaluation preprocessing is safe for
        # the square remote-sensing images used by the supplied datasets.
        use_train_augmentation = bool(dataset_opt.get("use_train_augmentation", False))
        self.transform = (
            train_transform
            if data_split == "train" and use_train_augmentation
            else eval_transform
        )

    def _annotation_error(self, message: str, cause: Optional[Exception] = None):
        if self.strict_annotations:
            if cause is None:
                raise ValueError(message)
            raise ValueError(message) from cause
        warnings.warn(f"{message}; using a whole-image box", RuntimeWarning, stacklevel=2)
        return torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32)

    def _load_all_boxes(self, image_name: str) -> tuple[tuple[float, ...], ...]:
        """Parse and cache all normalized boxes for one image."""
        if image_name in self._box_cache:
            return self._box_cache[image_name]
        xml_name = f"{Path(image_name).stem}.xml"
        candidates = (
            self.xml_path / xml_name,
            self.manifest_path.parent / "xml" / xml_name,
            self.manifest_path.parent / xml_name,
        )
        xml_path = next((path for path in candidates if path.is_file()), None)
        if xml_path is None:
            checked = ", ".join(str(path) for path in candidates)
            fallback = self._annotation_error(
                f"Missing XML annotation for {image_name} (checked: {checked})"
            )
            box = tuple(float(value) for value in fallback.tolist())
            boxes = (box,) * self.captions_per_image
            self._box_cache[image_name] = boxes
            return boxes

        try:
            root = ET.parse(xml_path).getroot()
            size = root.find("size")
            if size is None:
                raise ValueError("missing <size>")
            width = float(size.findtext("width", "0"))
            height = float(size.findtext("height", "0"))
            if width <= 0 or height <= 0:
                raise ValueError(f"invalid image size {width}x{height}")

            boxes: list[tuple[float, ...]] = []
            for obj in root.findall("object"):
                bounds = obj.find("bndbox")
                if bounds is None:
                    continue
                xmin = float(bounds.findtext("xmin", "nan"))
                ymin = float(bounds.findtext("ymin", "nan"))
                xmax = float(bounds.findtext("xmax", "nan"))
                ymax = float(bounds.findtext("ymax", "nan"))
                if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                    raise ValueError(f"invalid bounds {(xmin, ymin, xmax, ymax)}")
                boxes.append(
                    (
                        (xmin + xmax) / (2.0 * width),
                        (ymin + ymax) / (2.0 * height),
                        (xmax - xmin) / width,
                        (ymax - ymin) / height,
                    )
                )
        except (ET.ParseError, TypeError, ValueError) as exc:
            fallback = self._annotation_error(f"Malformed annotation {xml_path}: {exc}", exc)
            box = tuple(float(value) for value in fallback.tolist())
            boxes = (box,) * self.captions_per_image
            self._box_cache[image_name] = boxes
            return boxes
        result = tuple(boxes)
        self._box_cache[image_name] = result
        return result

    def load_box(self, image_name: str, box_index: int) -> Optional[torch.Tensor]:
        """Load one normalized ``cx, cy, w, h`` box for a caption."""
        boxes = self._load_all_boxes(image_name)

        if box_index >= len(boxes):
            if self.allow_incomplete_annotations:
                if (
                    self.warn_incomplete_annotations
                    and image_name not in self._warned_incomplete_annotations
                ):
                    warnings.warn(
                        f"Annotation for {image_name} has {len(boxes)} boxes for "
                        f"{self.captions_per_image} captions; unmatched captions are "
                        "excluded from grounding loss and metrics",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._warned_incomplete_annotations.add(image_name)
                return None
            return self._annotation_error(
                f"Annotation for {image_name} has {len(boxes)} boxes; "
                f"caption requires index {box_index}"
            )
        return torch.tensor(boxes[box_index], dtype=torch.float32)

    def __getitem__(self, index: int):
        image_name, caption_text, box_index, image_index = self.samples[index]
        caption = self.tokenizer(caption_text)[0]
        image_file = self.image_path / image_name

        if not image_file.is_file():
            raise FileNotFoundError(f"Image not found: {image_file}")
        try:
            with Image.open(image_file) as source:
                image = source.convert("RGB")
        except Exception as exc:
            if not self.allow_corrupt_images:
                raise RuntimeError(f"Could not read image {image_file}: {exc}") from exc
            warnings.warn(
                f"Could not read image {image_file}: {exc}; using a blank image",
                RuntimeWarning,
                stacklevel=2,
            )
            image = Image.new("RGB", (224, 224))

        image = self.transform(image)
        box = self.load_box(image_name, box_index)
        return image, caption, box, index, image_index

    def __len__(self) -> int:
        return self.length


def collate_fn(batch):
    images, captions, boxes, ids, _ = zip(*batch)
    images = torch.stack(images, dim=0)
    captions = torch.stack(captions, dim=0)
    lengths = torch.full((len(captions),), captions.shape[-1], dtype=torch.long)
    return images, captions, lengths, list(boxes), ids


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_precomp_loader(
    data_split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    opt: Mapping[str, Any],
) -> DataLoader:
    dataset = PrecompDataset(data_split, opt)
    generator = torch.Generator()
    split_offset = {"train": 0, "val": 1, "test": 2}.get(data_split, 3)
    generator.manual_seed(int(opt.get("seed", 2026)) + split_offset)
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=(
            num_workers > 0
            and bool(opt["dataset"].get("persistent_workers", False))
        ),
    )


def get_loaders(opt: Mapping[str, Any]) -> DataLoader:
    dataset_opt = opt["dataset"]
    return get_precomp_loader(
        "train",
        int(dataset_opt["batch_size"]),
        True,
        int(dataset_opt["workers"]),
        opt,
    )


def get_val_loader(opt: Mapping[str, Any]) -> DataLoader:
    dataset_opt = opt["dataset"]
    return get_precomp_loader(
        "val",
        int(dataset_opt["batch_size_val"]),
        False,
        int(dataset_opt["workers"]),
        opt,
    )


def get_test_loader(opt: Mapping[str, Any]) -> DataLoader:
    dataset_opt = opt["dataset"]
    return get_precomp_loader(
        "test",
        int(dataset_opt["batch_size_val"]),
        False,
        int(dataset_opt["workers"]),
        opt,
    )
