import torch
from pathlib import Path

# Image processing setting
REAL_WORLD_SIZE = 240

# Current Directory Path
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = BASE_DIR / "data"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
OUTPUT_BASE = BASE_DIR / "outputs"
LOG_DIR = OUTPUT_BASE / "logs"
EVALUATION_DIR = OUTPUT_BASE / "evaluation"
TRAIN_IMAGE_DIR = DATA_DIR / "all" / "data" / "train"
TRAIN_LABEL_PATH = DATA_DIR / "all" / "json" / "train_labels.xlsx"
TEST_IMAGE_DIR = DATA_DIR / "all" / "data" / "test"
TEST_LABEL_PATH = DATA_DIR / "all" / "json" / "test_labels.xlsx"
MASKING_DATA_DIR = DATA_DIR / "masking"
MASKING_TRAIN_DIR = MASKING_DATA_DIR / "train"
MASKING_TEST_DIR = MASKING_DATA_DIR / "test"

# Input & Output Directory
INPUT_DIR = DATA_DIR / "raw"
GENERATED_DIR = DATA_DIR / "generated" # for saving original image and masking image
PROCESSED_DIR = DATA_DIR / "processed" # saving path for cropped image

# model setting
MASKING_MODEL_PATH = CHECKPOINT_DIR / "Masking_Model.pth"
MULTIVIEW_MODEL_PATH = CHECKPOINT_DIR / "MultiViewModel.pth"
AP_MODEL_PATH  = CHECKPOINT_DIR / "AP.pth"
LAT_MODEL_PATH  = CHECKPOINT_DIR / "LAT.pth"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# Compatibility for existing notebooks and scripts.
MULTIVIEW__MODEL_PATH = MULTIVIEW_MODEL_PATH
