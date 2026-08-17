"""Validate dataset manifests, images, and XML annotations before a run."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from PIL import Image


def _load_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or "splits" not in manifest:
        raise ValueError(f"invalid dataset manifest: {path}")
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(options: dict, hash_assets: bool = False) -> dict:
    dataset = options["dataset"]
    manifest_path = Path(
        dataset.get("manifest_path", f"splits/{dataset['datatype']}.json")
    ).expanduser()
    manifest = _load_manifest(manifest_path)
    captions_per_image = int(
        dataset.get("captions_per_image", manifest.get("captions_per_image", 5))
    )
    image_path = Path(dataset["image_path"]).expanduser()
    xml_path = Path(dataset["xml_path"]).expanduser()
    result = {
        "dataset": dataset.get("datatype"),
        "captions_per_image": captions_per_image,
        "splits": {},
        "fatal_errors": [],
    }

    for split in ("train", "test"):
        split_entries = manifest.get("splits", {}).get(split)
        if not split_entries:
            result["fatal_errors"].append(f"{split}: missing split in {manifest_path}")
            continue

        filenames = []
        captions = []
        for index, entry in enumerate(split_entries):
            image_name = entry.get("image")
            entry_captions = entry.get("captions")
            if not image_name or not isinstance(entry_captions, list):
                result["fatal_errors"].append(
                    f"{split}: malformed entry {index} in {manifest_path}"
                )
                continue
            if len(entry_captions) != captions_per_image:
                result["fatal_errors"].append(
                    f"{split}: {image_name} has {len(entry_captions)} captions; "
                    f"expected {captions_per_image}"
                )
            filenames.append(str(image_name))
            captions.extend(str(caption) for caption in entry_captions)

        unique_filenames = list(dict.fromkeys(filenames))
        missing_images = []
        unreadable_images = []
        missing_xml = []
        malformed_xml = []
        invalid_boxes = []
        incomplete_images = []
        unlabeled_captions = 0
        image_sizes = {}

        for filename in unique_filenames:
            image_file = image_path / filename
            if not image_file.is_file():
                missing_images.append(filename)
            else:
                try:
                    with Image.open(image_file) as image:
                        image.verify()
                        size = image.size
                    image_sizes[f"{size[0]}x{size[1]}"] = (
                        image_sizes.get(f"{size[0]}x{size[1]}", 0) + 1
                    )
                except Exception as exc:
                    unreadable_images.append({"filename": filename, "error": str(exc)})

            xml_file = xml_path / f"{Path(filename).stem}.xml"
            if not xml_file.is_file():
                missing_xml.append(filename)
                continue
            try:
                root = ET.parse(xml_file).getroot()
                size = root.find("size")
                width = float(size.findtext("width", "0"))
                height = float(size.findtext("height", "0"))
                objects = root.findall("object")
                if len(objects) < captions_per_image:
                    incomplete_images.append({"filename": filename, "boxes": len(objects)})
                    unlabeled_captions += captions_per_image - len(objects)
                for obj in objects:
                    bounds = obj.find("bndbox")
                    xmin = float(bounds.findtext("xmin", "nan"))
                    ymin = float(bounds.findtext("ymin", "nan"))
                    xmax = float(bounds.findtext("xmax", "nan"))
                    ymax = float(bounds.findtext("ymax", "nan"))
                    if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                        invalid_boxes.append(
                            {"filename": filename, "box": [xmin, ymin, xmax, ymax]}
                        )
                        break
            except Exception as exc:
                malformed_xml.append({"filename": filename, "error": str(exc)})

        split_result = {
            "images": len(unique_filenames),
            "captions": len(captions),
            "image_sizes": image_sizes,
            "missing_images": missing_images,
            "unreadable_images": unreadable_images,
            "missing_xml": missing_xml,
            "malformed_xml": malformed_xml,
            "invalid_boxes": invalid_boxes,
            "incomplete_images": incomplete_images,
            "unlabeled_captions": unlabeled_captions,
        }
        if hash_assets:
            split_result["manifest_sha256"] = {
                manifest_path.name: _sha256(manifest_path),
            }
        result["splits"][split] = split_result
        for label, values in (
            ("missing images", missing_images),
            ("unreadable images", unreadable_images),
            ("missing XML", missing_xml),
            ("malformed XML", malformed_xml),
            ("invalid boxes", invalid_boxes),
        ):
            if values:
                result["fatal_errors"].append(f"{split}: {len(values)} {label}")

    checkpoint = options.get("model", {}).get("pretrained_checkpoint")
    if checkpoint:
        checkpoint_path = Path(checkpoint).expanduser()
        result["pretrained_checkpoint"] = {
            "path": str(checkpoint_path),
            "exists": checkpoint_path.is_file(),
        }
        if not checkpoint_path.is_file():
            result["fatal_errors"].append(
                f"pretrained checkpoint does not exist: {checkpoint_path}"
            )
        elif hash_assets:
            result["pretrained_checkpoint"]["sha256"] = _sha256(checkpoint_path)

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path_opt", help="Experiment YAML file.")
    parser.add_argument("--output", help="Optional JSON report path.")
    parser.add_argument(
        "--hash-assets",
        action="store_true",
        help="Hash manifests and the pretrained checkpoint (slower).",
    )
    args = parser.parse_args()
    with Path(args.path_opt).open("r", encoding="utf-8") as handle:
        options = yaml.safe_load(handle)
    report = validate_dataset(options, hash_assets=args.hash_assets)

    for split, details in report["splits"].items():
        print(
            f"{split}: {details['images']} images, {details['captions']} captions, "
            f"{len(details['incomplete_images'])} incomplete XMLs "
            f"({details['unlabeled_captions']} retrieval-only captions)"
        )
    if report["fatal_errors"]:
        print("Fatal errors:")
        for error in report["fatal_errors"]:
            print(f"- {error}")
    else:
        print("No fatal data errors found.")

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"Saved report to {output}")
    raise SystemExit(bool(report["fatal_errors"]))


if __name__ == "__main__":
    main()
