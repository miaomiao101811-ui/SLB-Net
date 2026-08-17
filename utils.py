from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch


def log_to_txt(contexts=None, filename="save.txt", mark=False, encoding="utf-8", mode="a"):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mark:
        text = "------------------------------------------------\n"
    elif isinstance(contexts, dict):
        text = "".join(f"{key} | {value}\n" for key, value in contexts.items())
    elif isinstance(contexts, list):
        text = "".join(str(item) for item in contexts)
    elif contexts is None:
        text = "\n"
    else:
        text = f"{contexts}\n"

    with path.open(mode, encoding=encoding) as handle:
        handle.write(text)


def run_log_path(options):
    return Path(options["logs"]["ckpt_save_path"]) / (
        f"{options['model']['name']}_{options['dataset']['datatype']}.txt"
    )


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        if self.count == 0:
            return str(self.val)
        return "%.4f (%.4f)" % (self.val, self.avg)


class LogCollector:
    def __init__(self):
        self.meters = OrderedDict()

    def update(self, key, value, n=1):
        if key not in self.meters:
            self.meters[key] = AverageMeter()
        self.meters[key].update(value, n)

    def __str__(self):
        return "  ".join(f"{key} {meter}" for key, meter in self.meters.items())

    def tb_log(self, tb_logger, prefix="", step=None):
        for key, meter in self.meters.items():
            tb_logger.log_value(prefix + key, meter.val, step=step)


def params_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def calcul_loss(
    scores,
    size,
    margin,
    loss_type="mse",
    max_violation=False,
    text_sim_matrix=None,
    param="0.8 | 5",
    reduction="sum",
):
    del loss_type, text_sim_matrix, param
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError(f"Expected a square score matrix, got {tuple(scores.shape)}")
    if scores.shape[0] != size:
        raise ValueError(f"size={size} does not match score matrix {tuple(scores.shape)}")

    diagonal = scores.diag().view(size, 1)
    cost_s = (margin + scores - diagonal.expand_as(scores)).clamp(min=0)
    cost_im = (margin + scores - diagonal.t().expand_as(scores)).clamp(min=0)

    diagonal_mask = torch.eye(scores.size(0), dtype=torch.bool, device=scores.device)
    cost_s = cost_s.masked_fill_(diagonal_mask, 0)
    cost_im = cost_im.masked_fill_(diagonal_mask, 0)

    if max_violation:
        cost_s = cost_s.max(1)[0]
        cost_im = cost_im.max(0)[0]

    total = cost_s.sum() + cost_im.sum()
    if reduction == "sum":
        return total
    if reduction in {"paper", "batch_mean"}:
        return total / (2 * size)
    if reduction == "mean":
        terms_per_direction = size if max_violation else size * max(size - 1, 1)
        return total / (2 * terms_per_direction)
    raise ValueError(f"Unsupported retrieval loss reduction: {reduction}")


def _recall_summary(ranks):
    ranks = np.asarray(ranks)
    return (
        100.0 * np.mean(ranks < 1),
        100.0 * np.mean(ranks < 5),
        100.0 * np.mean(ranks < 10),
        np.floor(np.median(ranks)) + 1,
        ranks.mean() + 1,
    )


def retrieval_metrics(similarities, captions_per_image=5, include_t2i=True):
    similarities = np.asarray(similarities)
    if similarities.ndim != 2:
        raise ValueError(f"Expected a 2-D similarity matrix, got {similarities.shape}")
    image_count, caption_count = similarities.shape
    if captions_per_image <= 0:
        raise ValueError("captions_per_image must be positive")
    if caption_count < image_count * captions_per_image:
        raise ValueError(
            f"Similarity matrix {similarities.shape} has too few captions for "
            f"captions_per_image={captions_per_image}"
        )

    i2t_ranks = np.zeros(image_count)
    i2t_top1 = np.zeros(image_count, dtype=np.int64)
    for image_index in range(image_count):
        order = np.argsort(similarities[image_index])[::-1]
        positives = range(
            captions_per_image * image_index,
            captions_per_image * (image_index + 1),
        )
        i2t_ranks[image_index] = min(np.where(order == index)[0][0] for index in positives)
        i2t_top1[image_index] = order[0]
    i2t = (_recall_summary(i2t_ranks), (i2t_ranks, i2t_top1))

    if not include_t2i:
        empty = (np.array([]), np.array([]))
        return i2t, ((float("nan"),) * 5, empty)
    if caption_count != image_count * captions_per_image:
        raise ValueError(
            "Text-to-image metrics require the full image set: "
            f"got {image_count} images and {caption_count} captions"
        )

    caption_scores = similarities.T
    t2i_ranks = np.zeros(caption_count)
    t2i_top1 = np.zeros(caption_count, dtype=np.int64)
    for caption_index in range(caption_count):
        order = np.argsort(caption_scores[caption_index])[::-1]
        target_image = caption_index // captions_per_image
        t2i_ranks[caption_index] = np.where(order == target_image)[0][0]
        t2i_top1[caption_index] = order[0]
    t2i = (_recall_summary(t2i_ranks), (t2i_ranks, t2i_top1))
    return i2t, t2i


def save_checkpoint(state, is_best, filename, prefix="", model_name=None):
    del filename
    if model_name is None:
        raise ValueError("model_name is required when saving a best checkpoint")
    if not is_best:
        return

    output_dir = Path(prefix)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{model_name}_best.pth.tar"
    torch.save(state, checkpoint_path)
