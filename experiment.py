"""Shared configuration, model, and checkpoint helpers."""

from __future__ import annotations

import importlib
import random
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional, Union

import numpy as np
import torch
import yaml


PathLike = Union[str, Path]


def load_options(path: PathLike) -> dict[str, Any]:
    """Load and minimally validate an experiment YAML file."""
    option_path = Path(path)
    with option_path.open("r", encoding="utf-8") as handle:
        options = yaml.safe_load(handle)

    if not isinstance(options, dict):
        raise ValueError(f"Expected a mapping in {option_path}, got {type(options).__name__}")

    required_sections = {"model", "dataset", "optim", "logs"}
    missing = sorted(required_sections.difference(options))
    if missing:
        raise ValueError(f"Missing required option sections in {option_path}: {', '.join(missing)}")

    return options


def import_model_module(model_options: Mapping[str, Any]):
    """Import the model module selected by the experiment options."""
    model_name = str(model_options["name"])
    module_name = model_options.get("module")
    if module_name is None:
        module_name = {
            "RemoteCLIP-ViT-B-32": "RemoteClip",
        }.get(model_name, model_name)

    try:
        return importlib.import_module(f"layers.{module_name}")
    except ModuleNotFoundError as exc:
        if exc.name == f"layers.{module_name}":
            raise ValueError(
                f"Model '{model_name}' maps to missing module layers.{module_name}. "
                "Set model.module in the YAML if the module has a different name."
            ) from exc
        raise


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch without forcing slower deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load(path: PathLike, map_location: Union[str, torch.device] = "cpu") -> Any:
    """Load trusted local checkpoints across PyTorch's weights_only API change."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def align_state_dict_prefix(
    state_dict: Mapping[str, Any], model_state: Mapping[str, Any]
) -> dict[str, Any]:
    """Align DataParallel's ``module.`` prefix with the target model."""
    if not state_dict:
        return dict(state_dict)

    checkpoint_has_prefix = all(key.startswith("module.") for key in state_dict)
    model_has_prefix = all(key.startswith("module.") for key in model_state)

    if checkpoint_has_prefix and not model_has_prefix:
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    if model_has_prefix and not checkpoint_has_prefix:
        return {f"module.{key}": value for key, value in state_dict.items()}
    return dict(state_dict)


def load_training_checkpoint(
    path: PathLike,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    *,
    strict: bool = True,
) -> MutableMapping[str, Any]:
    """Restore model and optional training state from a checkpoint."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch_load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, MutableMapping):
        checkpoint = {"model": checkpoint}

    state_dict = checkpoint.get("model", checkpoint)
    state_dict = align_state_dict_prefix(state_dict, model.state_dict())
    model.load_state_dict(state_dict, strict=strict)

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    real_model = model.module if hasattr(model, "module") else model
    real_model.Eiters = int(checkpoint.get("Eiters", getattr(real_model, "Eiters", 0)))
    return checkpoint


def model_device(model: torch.nn.Module) -> torch.device:
    """Return a model's parameter device."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def checkpoint_path_for_fold(options: Mapping[str, Any], fold: int) -> Path:
    """Return the best-checkpoint path for one run."""
    run_directory = run_directory_for_fold(options, fold)
    model_name = options["model"]["name"]
    return run_directory / f"{model_name}_best.pth.tar"


def run_directory_for_fold(options: Mapping[str, Any], fold: int) -> Path:
    """Return the configured output directory for one run."""
    root = Path(options["logs"]["ckpt_save_path"])
    experiment_name = options.get("k_fold", {}).get(
        "experiment_name", options["dataset"]["datatype"]
    )
    run_name = options["logs"].get("run_name")
    if run_name:
        return root / str(experiment_name) / str(run_name) / str(fold)
    return root / str(experiment_name) / str(fold)
