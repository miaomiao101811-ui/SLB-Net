"""Training and evaluation loops."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, Mapping, Optional

import numpy as np
import torch
from torchvision.ops import box_convert, box_iou

import utils
from experiment import model_device
from tensorboard_compat import tb_logger


def _real_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def _autocast(device: torch.device, enabled: bool = True):
    if device.type != "cuda" or not enabled:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type="cuda")


def _tb_tag(options: Optional[Mapping[str, Any]], name: str) -> str:
    if options is None:
        return name
    fold = options.get("k_fold", {}).get("current_num")
    if fold is None:
        return name
    prefix = (
        "run"
        if options.get("protocol", {}).get("test_used_for_model_selection")
        else "fold"
    )
    return f"{prefix}_{fold}/{name}"


def train(
    train_loader,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    opt: Mapping[str, Any],
):
    """Train for one epoch and return the collected loss meters."""
    grad_clip = float(opt["optim"].get("grad_clip", 0))
    max_violation = bool(opt["optim"].get("max_violation", False))
    margin = float(opt["optim"].get("margin", 0.2))
    retrieval_weight = float(opt["optim"].get("retrieval_loss_weight", 1.0))
    grounding_weight = float(opt["optim"].get("grounding_loss_weight", 1.0))
    if retrieval_weight < 0 or grounding_weight < 0:
        raise ValueError("Loss weights must be non-negative")
    if retrieval_weight == 0 and grounding_weight == 0:
        raise ValueError("At least one loss weight must be positive")
    retrieval_reduction = str(opt["optim"].get("retrieval_loss_reduction", "sum"))
    print_freq = int(opt["logs"].get("print_freq", 10))
    device = model_device(model)

    model.train()
    batch_time = utils.AverageMeter()
    data_time = utils.AverageMeter()
    train_logger = utils.LogCollector()
    end = time.time()

    for batch_index, train_data in enumerate(train_loader):
        images, captions, _, boxes, _ = train_data
        data_time.update(time.time() - end)

        images = images.to(device, non_blocking=device.type == "cuda")
        captions = captions.to(device, non_blocking=device.type == "cuda")
        boxes = [
            box.to(device, non_blocking=device.type == "cuda") if box is not None else None
            for box in boxes
        ]
        captions = captions.squeeze(1)

        scores, grounding_loss = model(images, captions, boxes)
        retrieval_loss = utils.calcul_loss(
            scores,
            images.size(0),
            margin,
            max_violation=max_violation,
            reduction=retrieval_reduction,
        )
        loss = (
            retrieval_weight * retrieval_loss
            + grounding_weight * grounding_loss
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        batch_size = images.size(0)
        train_logger.update("loss", loss.item(), batch_size)
        train_logger.update("retrieval_loss", retrieval_loss.item(), batch_size)
        train_logger.update("grounding_loss", grounding_loss.item(), batch_size)
        valid_grounding = sum(box is not None for box in boxes)
        train_logger.update("grounding_coverage", valid_grounding / batch_size, batch_size)
        batch_time.update(time.time() - end)
        end = time.time()

        real_model = _real_model(model)
        step = int(getattr(real_model, "Eiters", 0))
        tb_logger.log_value(_tb_tag(opt, "epoch"), epoch, step=step)
        tb_logger.log_value(_tb_tag(opt, "batch"), batch_index, step=step)
        tb_logger.log_value(
            _tb_tag(opt, "lr"), optimizer.param_groups[0]["lr"], step=step
        )
        train_logger.tb_log(tb_logger, prefix=_tb_tag(opt, "train/"), step=step)
        real_model.Eiters = step + 1

        if batch_index % print_freq == 0:
            message = (
                f"Epoch: [{epoch}][{batch_index}/{len(train_loader)}]\t"
                f"Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                f"Data {data_time.val:.3f} ({data_time.avg:.3f})\t"
                f"{train_logger}"
            )
            logging.info(message)
            utils.log_to_txt(
                message,
                utils.run_log_path(opt),
            )

    return train_logger


def _collect_evaluation_data(loader, captions_per_image: int):
    images = []
    captions = []
    boxes = []
    expected_id = 0

    for batch_images, batch_captions, _, batch_boxes, batch_ids in loader:
        for image, caption, box, sample_id in zip(
            batch_images, batch_captions, batch_boxes, batch_ids
        ):
            sample_id = int(sample_id)
            if sample_id != expected_id:
                raise ValueError(
                    "Evaluation loader must be sequential: "
                    f"expected sample {expected_id}, received {sample_id}"
                )
            if sample_id % captions_per_image == 0:
                images.append(image)
            captions.append(caption.squeeze(0) if caption.ndim == 2 else caption)
            boxes.append(box)
            expected_id += 1

    if not captions or len(captions) % captions_per_image:
        raise ValueError(
            f"Evaluation set has {len(captions)} captions, which is not divisible by "
            f"captions_per_image={captions_per_image}"
        )

    return torch.stack(images), torch.stack(captions), boxes


def _similarity_matrix(
    images: torch.Tensor,
    captions: torch.Tensor,
    model: torch.nn.Module,
    *,
    caption_batch_size: int,
    max_images: Optional[int] = None,
) -> np.ndarray:
    """Score every requested image-caption pair using inference-time conditioning."""
    device = model_device(model)
    image_count = len(images) if max_images is None else min(len(images), max_images)
    similarities = np.empty((image_count, len(captions)), dtype=np.float32)

    with torch.inference_mode():
        for image_index in range(image_count):
            if image_index % 10 == 0:
                print(f"\rScoring image {image_index}/{image_count}", end="", flush=True)
            image = images[image_index].unsqueeze(0).to(
                device, non_blocking=device.type == "cuda"
            )
            row = []
            for start in range(0, len(captions), caption_batch_size):
                text = captions[start : start + caption_batch_size].to(
                    device, non_blocking=device.type == "cuda"
                )
                image_batch = image.expand(len(text), -1, -1, -1)
                with _autocast(device):
                    pair_scores, _ = model(image_batch, text)
                row.append(pair_scores.diagonal().float().cpu())
            similarities[image_index] = torch.cat(row).numpy()
    print()
    return similarities


def _grounding_metrics(
    images: torch.Tensor,
    captions: torch.Tensor,
    target_boxes,
    model: torch.nn.Module,
    *,
    captions_per_image: int,
    batch_size: int,
    max_samples: Optional[int] = None,
) -> tuple[float, float, int, float, float, int]:
    """Compute fixed top-query and oracle-best-query grounding metrics.

    The first query follows the descending query-selection rank and requires no
    ground truth for selection. Oracle metrics additionally use ground truth through
    Hungarian matching.
    """
    real_model = _real_model(model)
    matcher = getattr(real_model, "matcher", None)

    device = model_device(model)
    requested_sample_count = (
        len(captions) if max_samples is None else min(len(captions), max_samples)
    )
    valid_sample_ids = [
        index for index in range(requested_sample_count) if target_boxes[index] is not None
    ]
    sample_count = len(valid_sample_ids)
    if sample_count == 0:
        return float("nan"), float("nan"), 0, float("nan"), float("nan"), 0
    top1_total_iou = 0.0
    top1_hits_at_50 = 0
    oracle_total_iou = 0.0
    oracle_hits_at_50 = 0

    with torch.inference_mode():
        for start in range(0, len(valid_sample_ids), batch_size):
            selected_ids = valid_sample_ids[start : start + batch_size]
            sample_ids = torch.tensor(selected_ids, dtype=torch.long)
            image_ids = torch.div(sample_ids, captions_per_image, rounding_mode="floor")
            image_batch = images[image_ids].to(device, non_blocking=device.type == "cuda")
            text_batch = captions[sample_ids].to(
                device, non_blocking=device.type == "cuda"
            )
            target_batch = torch.stack(
                [target_boxes[index] for index in selected_ids]
            ).to(device, non_blocking=device.type == "cuda")

            with _autocast(device):
                _, predicted_boxes = model(image_batch, text_batch)
            if not torch.is_tensor(predicted_boxes) or predicted_boxes.ndim != 3:
                return (
                    float("nan"),
                    float("nan"),
                    0,
                    float("nan"),
                    float("nan"),
                    0,
                )

            top1_boxes = predicted_boxes[:, 0].float()
            top1_xyxy = box_convert(top1_boxes, in_fmt="cxcywh", out_fmt="xyxy")
            target_xyxy = box_convert(
                target_batch.float(), in_fmt="cxcywh", out_fmt="xyxy"
            )
            top1_ious = box_iou(top1_xyxy, target_xyxy).diagonal()
            top1_total_iou += top1_ious.sum().item()
            top1_hits_at_50 += (top1_ious > 0.5).sum().item()

            if matcher is None:
                continue

            targets = [target.view(-1, 4) for target in target_batch]
            matches = matcher({"pred_boxes": predicted_boxes}, targets)
            batch_indices = torch.cat(
                [torch.full_like(source, index) for index, (source, _) in enumerate(matches)]
            )
            source_indices = torch.cat([source for source, _ in matches])
            best_boxes = predicted_boxes[batch_indices, source_indices].float()

            predicted_xyxy = box_convert(best_boxes, in_fmt="cxcywh", out_fmt="xyxy")
            ious = box_iou(predicted_xyxy, target_xyxy).diagonal()
            oracle_total_iou += ious.sum().item()
            oracle_hits_at_50 += (ious > 0.5).sum().item()

    oracle_samples = sample_count if matcher is not None else 0
    oracle_miou = (
        oracle_total_iou / oracle_samples if oracle_samples else float("nan")
    )
    oracle_acc50 = (
        oracle_hits_at_50 / oracle_samples if oracle_samples else float("nan")
    )
    return (
        top1_total_iou / sample_count,
        top1_hits_at_50 / sample_count,
        sample_count,
        oracle_miou,
        oracle_acc50,
        oracle_samples,
    )


def evaluate(
    loader,
    model: torch.nn.Module,
    *,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Evaluate retrieval and grounding metrics."""
    model.eval()
    captions_per_image = int(
        getattr(loader.dataset, "captions_per_image", 5)
    )
    images, captions, target_boxes = _collect_evaluation_data(
        loader, captions_per_image
    )
    max_images = min(len(images), 100) if fast_mode else None
    started = time.time()
    similarities = _similarity_matrix(
        images,
        captions,
        model,
        caption_batch_size=256,
        max_images=max_images,
    )

    (i2t, _), (t2i, _) = utils.retrieval_metrics(
        similarities,
        captions_per_image=captions_per_image,
        include_t2i=not fast_mode,
    )
    recalls = [*i2t[:3], *t2i[:3]] if not fast_mode else list(i2t[:3])
    mean_recall = float(np.mean(recalls))

    max_samples = (
        min(len(captions), len(similarities) * captions_per_image)
        if fast_mode
        else None
    )
    (
        top1_miou,
        top1_acc50,
        top1_grounding_samples,
        oracle_miou,
        oracle_acc50,
        grounding_samples,
    ) = _grounding_metrics(
        images,
        captions,
        target_boxes,
        model,
        captions_per_image=captions_per_image,
        batch_size=256,
        max_samples=max_samples,
    )

    metrics = {
        "i2t_r1": i2t[0],
        "i2t_r5": i2t[1],
        "i2t_r10": i2t[2],
        "i2t_medr": i2t[3],
        "i2t_meanr": i2t[4],
        "t2i_r1": t2i[0],
        "t2i_r5": t2i[1],
        "t2i_r10": t2i[2],
        "t2i_medr": t2i[3],
        "t2i_meanr": t2i[4],
        "mean_recall": mean_recall,
        "grounding_top1_miou": top1_miou,
        "grounding_top1_acc50": top1_acc50,
        "grounding_top1_samples": top1_grounding_samples,
        "oracle_grounding_miou": oracle_miou,
        "oracle_grounding_acc50": oracle_acc50,
        "grounding_samples": grounding_samples,
        "grounding_total_samples": (
            len(captions) if max_samples is None else min(len(captions), max_samples)
        ),
        "elapsed_seconds": time.time() - started,
        "fast_mode": fast_mode,
    }
    return metrics


def format_metrics(metrics: Mapping[str, Any]) -> str:
    t2i_line = (
        "t2i: disabled in fast mode"
        if np.isnan(metrics["t2i_r1"])
        else (
            f"t2i R@1:{metrics['t2i_r1']:.1f} R@5:{metrics['t2i_r5']:.1f} "
            f"R@10:{metrics['t2i_r10']:.1f} MedR:{metrics['t2i_medr']:.1f} "
            f"MeanR:{metrics['t2i_meanr']:.1f}"
        )
    )
    top1_grounding_line = (
        "grounding (fixed top-ranked query): unavailable"
        if np.isnan(metrics["grounding_top1_miou"])
        else (
            f"grounding (fixed top-ranked query) mIoU:"
            f"{metrics['grounding_top1_miou']:.4f} "
            f"Acc@0.5:{metrics['grounding_top1_acc50']:.4f} "
            f"(n={metrics['grounding_top1_samples']}/"
            f"{metrics['grounding_total_samples']})"
        )
    )
    oracle_grounding_line = (
        "oracle grounding: unavailable for this model"
        if np.isnan(metrics["oracle_grounding_miou"])
        else (
            f"oracle grounding (GT-selected query) mIoU:"
            f"{metrics['oracle_grounding_miou']:.4f} "
            f"Acc@0.5:{metrics['oracle_grounding_acc50']:.4f} "
            f"(n={metrics['grounding_samples']}/{metrics['grounding_total_samples']})"
        )
    )
    return (
        f"i2t R@1:{metrics['i2t_r1']:.1f} R@5:{metrics['i2t_r5']:.1f} "
        f"R@10:{metrics['i2t_r10']:.1f} MedR:{metrics['i2t_medr']:.1f} "
        f"MeanR:{metrics['i2t_meanr']:.1f}\n"
        f"{t2i_line}\n"
        f"Mean Recall (mR):{metrics['mean_recall']:.2f}\n"
        f"{top1_grounding_line}\n"
        f"{oracle_grounding_line}\n"
    )


def validate(
    loader,
    model: torch.nn.Module,
    fast_mode: bool = False,
    opt: Optional[Mapping[str, Any]] = None,
    metric_namespace: str = "validation",
):
    metrics = evaluate(loader, model, fast_mode=fast_mode)
    report = format_metrics(metrics)
    print(report)

    real_model = _real_model(model)
    step = int(getattr(real_model, "Eiters", 0))
    for key in (
        "i2t_r1",
        "i2t_r5",
        "i2t_r10",
        "t2i_r1",
        "t2i_r5",
        "t2i_r10",
        "mean_recall",
        "grounding_top1_miou",
        "grounding_top1_acc50",
        "oracle_grounding_miou",
        "oracle_grounding_acc50",
    ):
        if not np.isnan(metrics[key]):
            tb_logger.log_value(
                _tb_tag(opt, f"{metric_namespace}/{key}"), metrics[key], step=step
            )
    return metrics["mean_recall"], report


def validate_test(loader, model: torch.nn.Module):
    """Compatibility helper returning only the full retrieval similarity matrix."""
    model.eval()
    captions_per_image = int(getattr(loader.dataset, "captions_per_image", 5))
    images, captions, _ = _collect_evaluation_data(loader, captions_per_image)
    return _similarity_matrix(
        images,
        captions,
        model,
        caption_batch_size=256,
    )
