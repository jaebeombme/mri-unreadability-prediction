"""Labelled training datasets; inference datasets remain in dataset_loader.py."""
import os
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from .training_paths import patient_records, single_view_paths
from src.utils.preprocessing import normalize_masking_images

def _image_tensor(path):
    """Resize grayscale images while preserving 16-bit pixel intensities."""
    with Image.open(path) as image:
        image = image.convert("F").resize((512, 512), Image.Resampling.BILINEAR)
        array = np.array(image, dtype=np.float32)
    array = (array - array.min()) / (array.max() - array.min() + 1e-7)
    return torch.from_numpy(array).unsqueeze(0)


class SingleViewTrainingDataset(Dataset):
    """Shared lazy dataset, split, and augmentation for AP and LAT."""
    def __init__(self, root_dir, label, img_type, train=True, split_ratio=0.1, seed=42):
        self.img_dir = str(root_dir)
        paths = single_view_paths(root_dir, label, img_type)
        train_paths, val_paths = train_test_split(
            paths, test_size=split_ratio, random_state=seed
        )
        self.img_list = train_paths if train else val_paths
        self.label = label

        if train:
            if img_type == "AP":
                # Match the augmentation used by AP_Train.ipynb.
                self.transform = transforms.Compose([
                    transforms.RandomRotation(degrees=(-10, 10)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.5),
                    transforms.ColorJitter(brightness=0.2, contrast=0.1),
                    transforms.Normalize(mean=[0.5], std=[0.5]),
                ])
            else:
                # Keep the existing LAT augmentation unchanged.
                self.transform = transforms.Compose([
                    transforms.RandomRotation(degrees=(-5, 5)),
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                    transforms.RandomApply(
                        [transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.5
                    ),
                    transforms.ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2)),
                    transforms.Normalize(mean=[0.5], std=[0.5]),
                ])
        else:
            self.transform = transforms.Compose([
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ])

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_list[idx])
        image = _image_tensor(img_path)
        image = self.transform(image)
        return image, torch.tensor(self.label, dtype=torch.float32).unsqueeze(0)

APTrainingDataset = SingleViewTrainingDataset
LATTrainingDataset = SingleViewTrainingDataset

class ClassificationTestDataset(Dataset):
    """All labelled test patients, with the validation preprocessing and no split."""
    def __init__(self, root_dir, img_type, labels_path=None):
        if img_type not in ("AP", "LAT", "MultiView"):
            raise ValueError(f"Unknown view: {img_type}")
        self.records = patient_records(root_dir, labels_path)
        self.img_type = img_type
        self.transform = transforms.Normalize(mean=[0.5], std=[0.5])

    def __len__(self):
        return len(self.records)

    def _image(self, path):
        return self.transform(_image_tensor(path))

    def __getitem__(self, idx):
        ap_path, lat_path, label = self.records[idx]
        patient_id = os.path.basename(os.path.dirname(ap_path))
        if self.img_type == "MultiView":
            return self._image(ap_path), self._image(lat_path), label, patient_id
        path = ap_path if self.img_type == "AP" else lat_path
        return self._image(path), label, patient_id

class MultiViewTrainingDataset(Dataset):
    def __init__(self, root_dir, train=True, split_ratio=0.1, seed=42):
        self.root_dir = root_dir
        self.train = train
        self.data_dict = self._match_ap_lat()

        # Match the class-wise split and subject ordering used by AP and LAT.
        self.train_data, self.val_data = [], []
        for label in (0, 1):
            records = [record for record in self.data_dict if record[2] == label]
            train_records, val_records = train_test_split(
                records, test_size=split_ratio, random_state=seed,
            )
            self.train_data.extend(train_records)
            self.val_data.extend(val_records)
        
        self.transform_train = transforms.Compose([
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.5),
            transforms.ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2)),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

        self.transform_val = transforms.Compose([
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def _match_ap_lat(self):
        return patient_records(self.root_dir)

    def __len__(self):
        return len(self.train_data) if self.train else len(self.val_data)

    def __getitem__(self, idx):
        data = self.train_data if self.train else self.val_data
        ap_path, lat_path, label = data[idx]
        ap_image = _image_tensor(ap_path)
        lat_image = _image_tensor(lat_path)

        if self.train:
            ap_image = self.transform_train(ap_image)
            lat_image = self.transform_train(lat_image)
        else:
            ap_image = self.transform_val(ap_image)
            lat_image = self.transform_val(lat_image)

        img_name = os.path.basename(ap_path)
        subject_id = os.path.basename(os.path.dirname(ap_path))

        return ap_image, lat_image, subject_id, img_name, label

# Data load and class sampling
def balanced_sampler(label_0_dataset, label_1_dataset, batch_size=16):
    while True:
        indices_0 = random.sample(range(len(label_0_dataset)), batch_size // 2)
        indices_1 = random.sample(range(len(label_1_dataset)), batch_size // 2)
        batch = [label_0_dataset[i] for i in indices_0] + [label_1_dataset[i] for i in indices_1]
        random.shuffle(batch)
        yield [item[0] for item in batch], [item[1] for item in batch]

def masking_tensor_loaders(images, masks, batch_size=8, train_ratio=0.8):
    """Preserve the masking notebook's sequential train/validation split."""
    if len(images) != len(masks):
        raise ValueError("Image and mask counts must match")
    train_size = int(train_ratio * len(images))
    if not 0 < train_size < len(images):
        raise ValueError("Both training and validation sets must be nonempty")
    train_dataset = TensorDataset(images[:train_size], masks[:train_size])
    val_dataset = TensorDataset(images[train_size:], masks[train_size:])
    return (DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            DataLoader(val_dataset, batch_size=batch_size, shuffle=False))


class MaskingTrainingDataset(Dataset):
    """Load AP/LAT images and their masks from the same subject folder."""

    def __init__(self, root_dir, image_size=256, contrast_scale=1.5):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.contrast_scale = contrast_scale
        if image_size < 16 or image_size % 16:
            raise ValueError("image_size must be a positive multiple of 16")
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Subject directory does not exist: {self.root_dir}")
        self.pairs = []
        for subject_dir in sorted(self.root_dir.iterdir()):
            if not subject_dir.is_dir():
                continue
            for view in ("AP", "LAT"):
                image_path = subject_dir / f"{view}_{subject_dir.name}.png"
                if not image_path.is_file():
                    continue
                mask_path = image_path.with_name(f"{image_path.stem}_mask.png")
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Ground-truth mask missing: {mask_path}")
                self.pairs.append((image_path, mask_path))
        if not self.pairs:
            raise ValueError(f"No AP/LAT image/mask pairs found in {self.root_dir}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        size = (self.image_size, self.image_size)
        with Image.open(image_path) as image:
            array = np.array(
                image.convert("F").resize(size, Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        array = (array - array.min()) / (array.max() - array.min() + 1e-7)
        image = normalize_masking_images(
            torch.from_numpy(array)[None, None], self.contrast_scale,
        )[0]
        with Image.open(mask_path) as mask:
            array = np.array(
                mask.convert("L").resize(size, Image.Resampling.NEAREST),
                dtype=np.float32,
            ) / 255.0
        return image, torch.from_numpy(array).unsqueeze(0)
