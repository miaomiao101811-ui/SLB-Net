# SLB-Net Source Code

This directory contains the code needed to train and evaluate SLB-Net on the
RSITMD or RSICD splits. It does not include ablation scripts, sensitivity-study
launchers, repeated shell wrappers, checkpoints, logs, or generated results.

## Files

- `train.py`: training entry point.
- `test.py`: checkpoint evaluation entry point.
- `data.py`: image, caption, and XML-box loader.
- `engine.py`: training and evaluation loops.
- `utils.py`, `experiment.py`, `tensorboard_compat.py`: shared helpers.
- `layers/SLB-Net.py`: SLB-Net model.
- `option/*.yaml`: default RSITMD and RSICD settings.
- `splits/*.json`: filename and caption split manifests.
- `validate_data.py`: optional dataset check before training.

Raw images, XML annotations, pretrained CLIP/RemoteCLIP weights, and trained
checkpoints are external assets. Set their paths in the selected YAML file.

## Environment

Install a PyTorch build that matches the local CUDA setup, then install the
remaining packages:

```bash
python -m pip install -r requirements.txt
```

## Data Layout

Update these YAML fields before running:

- `dataset.image_path`: directory with the image files.
- `dataset.xml_path`: directory with Pascal VOC XML boxes.
- `dataset.manifest_path`: JSON split manifest for the selected dataset.
- `model.pretrained_checkpoint`: local CLIP/RemoteCLIP checkpoint.

The supplied JSON manifests assume five captions per image and contain `train`
and `test` entries grouped by image.

Optional preflight:

```bash
python validate_data.py option/RSITMD.yaml --output outputs/rsitmd_data_check.json
python validate_data.py option/RSICD.yaml --output outputs/rsicd_data_check.json
```

## Train

Run one training job:

```bash
python train.py --path-opt option/RSITMD.yaml --fold 0 --device cuda
```

Use `--device cpu` for a CPU check, or omit `--fold` when `k_fold.nums` is set
to the number of repeated runs desired.

## Evaluate

Evaluate the saved best checkpoint:

```bash
python test.py --path-opt option/RSITMD.yaml --fold 0 --device cuda \
  --output outputs/rsitmd_eval.json
```

The checkpoint is selected by mean recall on the configured test split, matching
the protocol used by this codebase.
