"""Training data indexing using the repository's common path configuration."""
from pathlib import Path

from src.utils import config
from src.utils.labels import load_subject_labels

TRAIN_DIR = config.TRAIN_IMAGE_DIR
TRAIN_LABELS = config.TRAIN_LABEL_PATH
TEST_DIR = config.TEST_IMAGE_DIR
TEST_LABELS = config.TEST_LABEL_PATH


def patient_records(root_dir, labels_path=None):
    root = Path(root_dir).resolve()
    if labels_path is None:
        labels_path = TEST_LABELS if root == TEST_DIR.resolve() else TRAIN_LABELS
    labels = load_subject_labels(labels_path)
    records = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name not in labels:
            raise ValueError(f"Missing label for {folder.name} in {labels_path}")
        label = labels[folder.name]
        if label not in (0, 1):
            raise ValueError(f"Invalid binary label for {folder.name}: {label}")
        ap = folder / f"AP_{folder.name}.png"
        lat = folder / f"LAT_{folder.name}.png"
        if not ap.is_file() or not lat.is_file():
            raise FileNotFoundError(f"AP/LAT image pair missing in {folder}")
        records.append((str(ap), str(lat), label))
    if not records:
        raise ValueError(f"No subject image pairs found in {root}")
    return records


def single_view_paths(root_dir, label, img_type):
    if img_type not in ("AP", "LAT"):
        raise ValueError(f"Unknown view: {img_type}")
    index = 0 if img_type == "AP" else 1
    return [row[index] for row in patient_records(root_dir) if row[2] == label]
