# Predicting MRI Unreadability from Radiographs of Metallic Implants

## Installation

```bash
pip install -r requirements.txt
```

## Data Preparation

Place one AP and one LAT DICOM file per subject under `data/raw/`. Use the subject ID as the folder name, for example `subject001`.

```text
data/
└── raw/
    └── subject001/
        ├── AP/
        │   └── image.dcm
        └── LAT/
            └── image.dcm
```

## Train

See [src/train/README.md](src/train/README.md) for training notebooks and data preparation.

## Inference

Place the trained weights in `checkpoints/`:

```text
checkpoints/
├── Masking_Model.pth
├── AP.pth
├── LAT.pth
└── MultiViewModel.pth
```

Run inference on a single subject:

```bash
python run_single.py --subject-id <subject_id>
```

`--subject-id` specifies the folder name under `data/raw/`. `--patient` is also accepted. Results are saved to `outputs/<subject_id>_result.json`.

Run inference on all cases in `data/raw/`:

```bash
python run.py
```

Options for `run.py`:

| Option | Description |
| --- | --- |
| `--raw-image-dir <path>` | DICOM input root. Default: `data/raw/`. |
| `--processed-input-dir <path>` | Read cropped images from patient folders and skip preprocessing. Cannot be combined with `--raw-image-dir`. |
| `--processed-image-dir <path>` | Cropped image output directory. Default: `data/processed/`. |
| `--generated-dir <path>` | Original PNG and mask output directory. Default: `data/generated/`. |
| `--output-dir <path>` | Prediction and evaluation output directory. Default: `outputs/`. |
| `--labels <path>` | Optional JSON labels for evaluation, e.g. `[{"ID": "subject001", "label": 0}]`. |
| `-h`, `--help` | Show available options and exit. |

Batch predictions are saved to `outputs/summary.xlsx`. Evaluation reports are saved to `outputs/evaluation/` when `--labels` is provided. Prediction probabilities are percentages (0–100).

Run commands from the repository root. Default data, checkpoint, and output paths are resolved from the repository root; custom relative paths are resolved from the current working directory.
