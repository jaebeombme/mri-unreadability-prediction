# Training

All paths below are relative to the repository root. Dataset and checkpoint paths are configured in [src/utils/config.py](../utils/config.py).

## Classification Data

Prepare grayscale images cropped to the implant region and resized to 512 × 512. Use the subject ID as the case folder name, and prefix each image filename with its view (`AP_` or `LAT_`).

```text
data/
└── all/
    ├── data/
    │   ├── train/
    │   │   ├── subject001/
    │   │   │   ├── AP_subject001.png
    │   │   │   └── LAT_subject001.png
    │   │   └── subject002/
    │   │       ├── AP_subject002.png
    │   │       └── LAT_subject002.png
    │   └── test/
    │       └── subject003/
    │           ├── AP_subject003.png
    │           └── LAT_subject003.png
    └── json/
        ├── train_labels.xlsx
        └── test_labels.xlsx
```

Each label spreadsheet must contain `subject_id` and `label` columns. Case IDs must match the image folder names, and labels must be binary (`0` or `1`).

| subject_id | label |
| --- | --- |
| subject001 | 0 |
| subject002 | 1 |

`train_labels.xlsx` describes the training data; `test_labels.xlsx` describes the separate test data. The notebooks split the training data into training and validation subsets. Each classification subject must contain both AP and LAT images. AP, LAT, and MultiView use the same class-wise 90/10 train/validation split with seed 42 when the subject list and split settings match.

## Masking Data

Use uncropped grayscale X-ray PNGs exported from DICOMs with the same VOI LUT processing used during inference. Place the original images and their masks together under `data/masking/{train,test}/<subject_id>/`. Append `_mask` to the corresponding image stem. Masks use `0` for background and `255` for the implant, and must annotate the original image at the same pixel coordinates. Classification labels are not required.

```text
data/
└── masking/
    ├── train/
    │   └── subject001/
    │       ├── AP_subject001.png
    │       ├── AP_subject001_mask.png
    │       ├── LAT_subject001.png
    │       └── LAT_subject001_mask.png
    └── test/
        └── subject002/
            ├── AP_subject002.png
            ├── AP_subject002_mask.png
            ├── LAT_subject002.png
            └── LAT_subject002_mask.png
```

The masking dataset resizes the full images and masks to 256 × 256. The sorted subjects are split sequentially into 80% training and 20% validation subjects, keeping all views of a subject in the same split. Every input image must have its matching mask. Test evaluation uses all annotated test images.

## Notebooks

Open the corresponding notebook from the repository root or `src/train/` and run its cells from top to bottom. Each notebook defines its settings, creates a trainer from `trainer.py`, and calls `fit()`, `plot_history()`, and `evaluate_test()`.

| Model | Notebook | Saved checkpoint |
| --- | --- | --- |
| Masking | [MaskingTrain.ipynb](MaskingTrain.ipynb) | `checkpoints/Masking_Model.pth` |
| AP | [AP_Train.ipynb](AP_Train.ipynb) | `checkpoints/AP.pth` |
| LAT | [LAT_Train.ipynb](LAT_Train.ipynb) | `checkpoints/LAT.pth` |
| MultiView | [MultiViewTrain.ipynb](MultiViewTrain.ipynb) | `checkpoints/MultiViewModel.pth` |

Train AP and LAT before MultiView, which loads `checkpoints/AP.pth` and `checkpoints/LAT.pth` as its initial backbone weights.

Masking uses Adam with an equal-weight BCE and Dice loss. Its test evaluation saves predicted masks to `outputs/masking/predictions/` and IoU/Dice metrics to `outputs/masking/evaluation/`. TensorBoard logs are saved to `outputs/logs/masking/`.
