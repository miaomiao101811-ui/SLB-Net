"""Evaluate trained checkpoints on the test split used for epoch selection."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import data
import engine
import utils
from experiment import (
    checkpoint_path_for_fold,
    import_model_module,
    load_options,
    load_training_checkpoint,
    seed_everything,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate retrieval checkpoints on test data.")
    parser.add_argument(
        "--path-opt",
        "--path_opt",
        dest="path_opt",
        default="option/RSITMD.yaml",
        help="Experiment YAML file.",
    )
    parser.add_argument("--checkpoint", help="Explicit checkpoint path (single-run evaluation).")
    parser.add_argument("--run-name", help="Override logs.run_name when inferring checkpoints.")
    parser.add_argument(
        "--fold", type=int, help="Repeated-run index to evaluate (default: YAML current_num)."
    )
    parser.add_argument(
        "--all-folds",
        "--all-runs",
        dest="all_runs",
        action="store_true",
        help="Evaluate and aggregate every configured repeated run.",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto", help="Evaluation device."
    )
    parser.add_argument("--fast", action="store_true", help="Run a partial evaluation.")
    parser.add_argument("--output", help="Optional JSON results path.")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def _legacy_checkpoint_path(options, run_index: int) -> Path:
    root = Path(options["logs"]["ckpt_save_path"])
    experiment = options.get("k_fold", {}).get(
        "experiment_name", options["dataset"]["datatype"]
    )
    return root / str(experiment) / str(run_index) / f"{options['model']['name']}_best.pth.tar"


def infer_checkpoint(options, run_index: int) -> Path:
    candidates = [
        checkpoint_path_for_fold(options, run_index),
        _legacy_checkpoint_path(options, run_index),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = "\n".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"No checkpoint found for run {run_index}. Checked:\n{checked}"
    )


def evaluate_checkpoint(options, checkpoint_path: Path, device: torch.device, fast: bool):
    models = import_model_module(options["model"])
    model = models.factory(
        options["model"],
        cuda=device.type == "cuda",
        data_parallel=False,
    )
    model.to(device)
    checkpoint = load_training_checkpoint(checkpoint_path, model, strict=True)
    test_loader = data.get_test_loader(options)
    print(
        f"Loaded {checkpoint_path} "
        f"(epoch={checkpoint.get('epoch', 'unknown')}, parameters={utils.params_count(model):,})"
    )
    metrics = engine.evaluate(test_loader, model, fast_mode=fast)
    metrics["checkpoint_epoch"] = int(checkpoint.get("epoch", -1))
    metrics["checkpoint_selection_split"] = checkpoint.get(
        "protocol", {}
    ).get("checkpoint_selection_split", "unrecorded")
    print(engine.format_metrics(metrics))
    return metrics


def _json_safe(metrics):
    result = {}
    for key, value in metrics.items():
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            value = None
        result[key] = value
    return result


def main():
    args = parse_args()
    if args.checkpoint and args.all_runs:
        raise ValueError("--checkpoint and --all-runs cannot be used together")

    base_options = load_options(args.path_opt)
    if args.run_name:
        if Path(args.run_name).name != args.run_name or args.run_name in {".", ".."}:
            raise ValueError("--run-name must be a single directory name")
        base_options["logs"]["run_name"] = args.run_name
    seed_everything(int(base_options.get("seed", 2026)))
    device = resolve_device(args.device)
    num_runs = int(base_options.get("k_fold", {}).get("nums", 1))
    if args.all_runs:
        runs = list(range(num_runs))
    else:
        run_index = args.fold
        if run_index is None:
            run_index = int(base_options.get("k_fold", {}).get("current_num", 0))
        runs = [run_index]
    if any(run < 0 or run >= num_runs for run in runs):
        raise ValueError(f"Run index must be between 0 and {num_runs - 1}")

    results = []
    for run_index in runs:
        options = copy.deepcopy(base_options)
        options.setdefault("k_fold", {})["current_num"] = run_index
        checkpoint_path = (
            Path(args.checkpoint)
            if args.checkpoint
            else infer_checkpoint(options, run_index)
        )
        print(f"\n=== Test-selected run {run_index + 1}/{num_runs} on {device} ===")
        metrics = evaluate_checkpoint(options, checkpoint_path, device, args.fast)
        results.append(
            {
                # Keep fold for consumers of older result JSONs.
                "fold": run_index,
                "run_index": run_index,
                "checkpoint": str(checkpoint_path),
                "metrics": _json_safe(metrics),
            }
        )
        del metrics
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = None
    if len(results) > 1:
        keys = (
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
        )
        summary = {}
        print("\n=== Repeated-run test summary (mean ± sample std) ===")
        for key in keys:
            values = [
                item["metrics"][key]
                for item in results
                if item["metrics"][key] is not None
            ]
            if values:
                values = np.asarray(values, dtype=float)
                summary[key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                }
                print(f"{key}: {summary[key]['mean']:.4f} ± {summary[key]['std']:.4f}")
            else:
                summary[key] = {"mean": None, "std": None}
                print(f"{key}: unavailable")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {"runs": results, "folds": results, "summary": summary},
                handle,
                indent=2,
                allow_nan=False,
            )
        print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
