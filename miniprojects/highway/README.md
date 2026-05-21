# Mini2 Traffic Vehicle Recognition

This repository contains runnable Python code for training, evaluating, and running video inference with a UA-DETRAC vehicle detector. Large local artifacts are intentionally excluded from the repo: no videos, datasets, trained model files, virtual environments, or generated outputs should be committed.

## Features

- Train Faster R-CNN detectors with `torchvision`.
- Load UA-DETRAC data from the original XML layout or the Hugging Face CSV layout.
- Evaluate precision, recall, F1, and mAP@0.5.
- Run video inference with simple tracking, directional line counting, road-load metrics, and traffic-flow metrics.
- Calibrate line-counting parameters for a target count range.

## Repository Files

```text
.
├── calibrate_count.py       # Parameter sweep for directional vehicle counts
├── checkpoint_utils.py      # Checkpoint save/load helpers
├── counting.py              # Directional line-counting logic
├── detrac_dataset.py        # UA-DETRAC XML and CSV datasets
├── inference.py             # Video inference and traffic metrics
├── metrics.py               # Detection metrics
├── modeling.py              # Faster R-CNN model factory
├── setup_detrac.py          # Optional dataset downloader/extractor
├── test.py                  # Evaluation script for XML-format data
├── train.py                 # Training script
├── requirements.txt
└── tests/
```

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`torch` and `torchvision` wheels vary by operating system and CUDA version. If the default install does not match your GPU setup, install the matching PyTorch build from the official PyTorch instructions before installing the rest of the requirements.

## Data

The dataset is not included in this repository. Use one of these layouts locally.

Original UA-DETRAC XML layout:

```text
DETRAC-Images/
  MVI_20011/
    img00001.jpg
    ...
DETRAC-Train-Annotations-XML/
  MVI_20011.xml
  ...
```

Hugging Face CSV layout:

```text
DETRAC-Images/
  detrac_1_MVI_20011/
    img00001.jpg
    annotations.csv
    ...
```

Optional downloader:

```bash
python setup_detrac.py --source hf
```

This creates local data folders or links that are ignored by git.

## Train

Quick CSV-format training run:

```bash
python train.py \
  --dataset_format csv \
  --annotations_dir DETRAC-Images \
  --images_root DETRAC-Images \
  --epochs 1 \
  --batch_size 1 \
  --max_sequences 2 \
  --max_frames_per_sequence 100 \
  --model_name small \
  --output_dir outputs
```

Original XML-format training run:

```bash
python train.py \
  --dataset_format xml \
  --annotations_dir DETRAC-Train-Annotations-XML \
  --images_root DETRAC-Images \
  --epochs 1 \
  --batch_size 1 \
  --model_name small \
  --output_dir outputs
```

Training writes `model.pt`, `loss_curve.png`, and `val_f1_curve.png` under the selected output directory. Those files are ignored by git.

## Evaluate

Evaluate an XML sequence:

```bash
python test.py \
  --image_dir DETRAC-Images/MVI_20011 \
  --xml_path DETRAC-Train-Annotations-XML/MVI_20011.xml \
  --model_path outputs/model.pt \
  --model_name small
```

## Video Inference

Run inference on a local video:

```bash
python inference.py \
  --video_path path/to/input.mp4 \
  --model_path outputs/model.pt \
  --model_name small \
  --output_path outputs/annotated_output.mp4 \
  --flow_window_sec 60
```

For a count-only run without writing an annotated video:

```bash
python inference.py \
  --video_path path/to/input.mp4 \
  --model_path outputs/model.pt \
  --model_name small \
  --no_output_video \
  --event_csv_path outputs/events.csv \
  --summary_path outputs/summary.txt
```

## Calibrate Counting

Sweep score, line, and tracker parameters, then run a final inference command using the best trial:

```bash
python calibrate_count.py \
  --video_path path/to/input.mp4 \
  --model_path outputs/model.pt \
  --model_name small \
  --expected_count 120 \
  --skip_final_video
```

## Tests

Run the lightweight unit tests:

```bash
python -m unittest discover -s tests
```

## GitHub Cleanup Policy

Keep the repository code-only. Do not commit:

- videos: `*.mp4`, `*.avi`, `*.mov`, `*.mkv`, `*.webm`
- datasets and archives: `data/`, `datasets/`, `*.zip`, `*.tar.gz`, `*.csv`, `*.jsonl`, `*.parquet`, `*.npy`, `*.npz`
- trained models: `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.h5`, `*.safetensors`
- generated outputs: `outputs/`, `runs/`, `artifacts/`
- local environments and caches: `.venv/`, `venv/`, `__pycache__/`
