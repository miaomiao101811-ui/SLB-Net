"""Train on the full training split and select checkpoints on the test split."""

from __future__ import annotations

import argparse
import copy
import logging
import platform
import random
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
import yaml
from transformers import get_cosine_schedule_with_warmup

import data
import engine
import utils
from experiment import (
    import_model_module,
    load_options,
    load_training_checkpoint,
    run_directory_for_fold,
    seed_everything,
)
from tensorboard_compat import tb_logger


PROTOCOL = {
    "training_split": "train",
    "checkpoint_selection_split": "test",
    "creates_validation_split": False,
    "test_used_for_model_selection": True,
    "objective_schema": "paper_normalized_v1",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train an image-text retrieval model on the full training set and "
            "select checkpoints on the test set."
        )
    )
    parser.add_argument(
        "--path-opt",
        "--path_opt",
        dest="path_opt",
        default="option/RSITMD.yaml",
        help="Experiment YAML file.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        help="Train only this repeated-run index (default: all configured runs).",
    )
    parser.add_argument("--resume", help="Checkpoint to resume; requires --fold.")
    parser.add_argument("--seed", type=int, help="Override the YAML seed.")
    parser.add_argument("--run-name", help="Override logs.run_name for a separate output namespace.")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Training device.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow a new best checkpoint to replace an existing run checkpoint.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def build_optimizer(model: torch.nn.Module, options: Mapping[str, Any]):
    optim_options = options["optim"]
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("The selected model has no trainable parameters")

    optimizer_name = str(optim_options.get("optimizer", "adam")).lower()
    kwargs = {
        "lr": float(optim_options["lr"]),
        "weight_decay": float(optim_options.get("weight_decay", 0.01)),
    }
    if optimizer_name == "adam":
        return torch.optim.Adam(parameters, **kwargs)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(parameters, **kwargs)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def _rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def should_evaluate_epoch(epoch: int, epochs: int, eval_step: int) -> bool:
    """Return whether a one-based cadence or the final epoch requires evaluation."""
    if eval_step <= 0:
        raise ValueError("logs.eval_step must be positive")
    return (epoch + 1) % eval_step == 0 or epoch == epochs - 1


def _write_run_metadata(options: Mapping[str, Any], run_directory: Path) -> None:
    run_directory.mkdir(parents=True, exist_ok=True)
    with (run_directory / "options.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(options), handle, sort_keys=False)
    metadata = {
        "python": platform.python_version(),
        # torch.__version__ is a TorchVersion instance in recent PyTorch
        # releases.  It behaves like a string but PyYAML's SafeDumper only
        # accepts the built-in str type.
        "torch": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": (
            str(torch.version.cuda) if torch.version.cuda is not None else None
        ),
        "seed": int(options["seed"]),
        "protocol": dict(options.get("protocol", PROTOCOL)),
    }
    with (run_directory / "environment.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(metadata, handle, sort_keys=False)


def train_fold(
    options: dict[str, Any],
    device: torch.device,
    *,
    resume: Optional[str] = None,
    overwrite: bool = False,
):
    options.setdefault("protocol", dict(PROTOCOL))
    run_directory = Path(options["logs"]["ckpt_save_path"])
    run_directory.mkdir(parents=True, exist_ok=True)
    best_checkpoint = run_directory / f"{options['model']['name']}_best.pth.tar"
    if best_checkpoint.exists() and resume is None and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint {best_checkpoint}. "
            "Use --resume, choose a new logs.run_name, or pass --overwrite."
        )

    _write_run_metadata(options, run_directory)
    models = import_model_module(options["model"])

    print(f"Creating {options['model']['name']} on {device}...")
    model = models.factory(
        options["model"],
        cuda=device.type == "cuda",
        data_parallel=False,
    )
    model.to(device)
    print(f"Model parameters: {utils.params_count(model):,}")

    train_loader = data.get_loaders(options)
    selection_loader = data.get_test_loader(options)
    optimizer = build_optimizer(model, options)
    total_steps = int(options["optim"]["epochs"]) * len(train_loader)
    warmup_steps = int(options["optim"].get("warmup_epochs", 5)) * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(warmup_steps, total_steps),
        num_training_steps=total_steps,
    )

    start_epoch = 0
    best_mean_recall = float("-inf")
    best_report = ""
    resume_path = resume or options["optim"].get("resume")
    if resume_path:
        checkpoint = load_training_checkpoint(
            resume_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            strict=True,
        )
        if checkpoint.get("protocol") != options["protocol"]:
            raise ValueError(
                "The resume checkpoint was created with a different or unrecorded "
                "data-selection protocol. Do not resume optimizer/scheduler state "
                "from a validation-split run; start a new full-training run instead."
            )
        start_epoch = int(checkpoint.get("epoch", 0))
        best_mean_recall = float(
            checkpoint.get(
                "best_test_mean_recall",
                checkpoint.get("best_mean_recall", checkpoint.get("best_rsum", float("-inf"))),
            )
        )
        best_report = str(checkpoint.get("best_report", ""))
        _restore_rng_state(checkpoint.get("rng_state"))
        if checkpoint.get("data_loader_generator_state") is not None:
            train_loader.generator.set_state(checkpoint["data_loader_generator_state"])
        print(
            f"Resumed {resume_path} at epoch {start_epoch}; "
            f"best test-selected mR={best_mean_recall:.2f}"
        )

    epochs = int(options["optim"]["epochs"])
    eval_step = int(options["logs"].get("eval_step", 1))
    for epoch in range(start_epoch, epochs):
        engine.train(train_loader, model, optimizer, scheduler, epoch, options)
        if not should_evaluate_epoch(epoch, epochs, eval_step):
            continue

        mean_recall, report = engine.validate(
            selection_loader,
            model,
            opt=options,
            metric_namespace="test_selection",
        )
        is_best = mean_recall > best_mean_recall
        if is_best:
            best_mean_recall = mean_recall
            best_report = report

        real_model = model.module if hasattr(model, "module") else model
        utils.save_checkpoint(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "protocol": dict(options["protocol"]),
                "best_test_mean_recall": best_mean_recall,
                "best_mean_recall": best_mean_recall,
                # Retained for older consumers; this value is mean recall, not rSum.
                "best_rsum": best_mean_recall,
                "best_report": best_report,
                "options": options,
                "Eiters": int(getattr(real_model, "Eiters", 0)),
                "rng_state": _rng_state(),
                "data_loader_generator_state": train_loader.generator.get_state(),
            },
            is_best,
            filename=f"epoch_{epoch + 1}.pth.tar",
            prefix=run_directory,
            model_name=options["model"]["name"],
        )
        utils.log_to_txt(
            f"Epoch {epoch + 1}\n{report}\n"
            f"Best test-selected mR: {best_mean_recall:.2f}",
            utils.run_log_path(options),
        )

    return best_mean_recall, best_report


def prepare_run_options(
    base_options: Mapping[str, Any],
    run_index: int,
    run_directory: Path,
    seed: int,
) -> dict[str, Any]:
    options = copy.deepcopy(base_options)
    options["seed"] = seed + run_index
    options.setdefault("k_fold", {})["current_num"] = run_index
    # Repeated runs use the configured train manifests.
    options["dataset"].pop("split_path", None)
    options["protocol"] = dict(PROTOCOL)
    options["logs"]["ckpt_save_path"] = str(run_directory)
    return options


def main():
    args = parse_args()
    base_options = load_options(args.path_opt)
    if args.run_name:
        if Path(args.run_name).name != args.run_name or args.run_name in {".", ".."}:
            raise ValueError("--run-name must be a single directory name")
        base_options["logs"]["run_name"] = args.run_name
    seed = int(args.seed if args.seed is not None else base_options.get("seed", 2026))
    base_options["seed"] = seed
    num_runs = int(base_options.get("k_fold", {}).get("nums", 1))
    runs = [args.fold] if args.fold is not None else list(range(num_runs))
    if any(run < 0 or run >= num_runs for run in runs):
        raise ValueError(f"Run index must be between 0 and {num_runs - 1}")
    if args.resume and len(runs) != 1:
        raise ValueError("--resume requires --fold so its target is unambiguous")

    run_directories = {
        run: run_directory_for_fold(base_options, run) for run in range(num_runs)
    }
    if not args.resume and not args.overwrite:
        for run in runs:
            checkpoint_path = (
                run_directories[run] / f"{base_options['model']['name']}_best.pth.tar"
            )
            if checkpoint_path.exists():
                raise FileExistsError(
                    f"Refusing to modify existing run {checkpoint_path}. "
                    "Resume it, choose a new logs.run_name, or pass --overwrite."
                )
    run_root = run_directories[0].parent
    tb_logger.configure(str(run_root / "tensorboard"), flush_secs=5)
    device = resolve_device(args.device)
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)

    for run in runs:
        print(f"\n=== Run {run + 1}/{num_runs} (full train, test selection) ===")
        options = prepare_run_options(
            base_options,
            run,
            run_directories[run],
            seed,
        )
        train_fold(
            options,
            device,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
