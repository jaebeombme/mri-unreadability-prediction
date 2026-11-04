"""Classification and masking trainers, checkpointing and evaluation."""
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from src.data.training_dataset import (
    SingleViewTrainingDataset, MultiViewTrainingDataset, ClassificationTestDataset, balanced_sampler,
)
from src.data.training_paths import TEST_DIR, TEST_LABELS
from src.utils import config
from src.train.evaluation import evaluate_binary_predictions
from src.model.SingleViewModel import ResNet50
from src.model.MultiViewModel import MultiViewResNet50


class EarlyStopping:
    def __init__(self, patience=20, delta=0.001):
        self.patience = patience
        self.delta = delta
        self.best_loss = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None or (
            val_loss < self.best_loss and val_loss <= self.best_loss - self.delta
        ):
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            self.early_stop = self.counter >= self.patience


def build_single_view_loaders(root_dir, img_type, batch_size=16, split_ratio=0.1, seed=42):
    if batch_size < 2 or batch_size % 2:
        raise ValueError("batch_size must be an even number >= 2")
    train = [SingleViewTrainingDataset(root_dir, label, img_type, True, split_ratio, seed)
             for label in (0, 1)]
    val = [SingleViewTrainingDataset(root_dir, label, img_type, False, split_ratio, seed)
           for label in (0, 1)]
    if min(map(len, train)) < batch_size // 2:
        raise ValueError("Each training class needs at least batch_size // 2 samples")
    sampler = balanced_sampler(*train, batch_size=batch_size)
    val_loader = DataLoader(ConcatDataset(val), batch_size=batch_size, shuffle=False)
    steps = max(1, len(train[0]) // (batch_size // 2))
    return train, sampler, val_loader, steps


class SingleViewTrainer:
    """Own the model, optimizer, datasets, metrics and checkpoint for one view.

    ``fit()`` runs the configured number of additional epochs and returns the
    model and accumulated history. It preserves optimizer and stopping state
    between calls; this is not a checkpoint-resume API.
    """

    def __init__(self, root_dir, img_type, save_path, *, batch_size=16, epochs=50,
                 lr=1e-3, weight_decay=1e-4, patience=20,
                 split_ratio=0.1, seed=42, device=None, model=None):
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.img_type = img_type
        self.epochs = epochs
        self.device = torch.device(device if device is not None else
                                   "cuda" if torch.cuda.is_available() else "cpu")
        self.train_datasets, self.train_sampler, self.val_loader, self.train_steps = build_single_view_loaders(
            root_dir, img_type, batch_size, split_ratio, seed
        )
        if len(self.val_loader.dataset) == 0:
            raise ValueError("The validation set is empty")
        self.model = (ResNet50() if model is None else model).to(self.device)
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.early_stopping = EarlyStopping(patience=patience)
        self.best_val_loss = float("inf")
        self.save_path = Path(save_path)
        self.history = {key: [] for key in ("train_loss", "val_loss", "train_acc", "val_acc")}

    def train_epoch(self):
        self.model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for _ in range(self.train_steps):
            inputs, labels = next(self.train_sampler)
            inputs, labels = torch.stack(inputs).to(self.device), torch.stack(labels).to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += ((torch.sigmoid(outputs) >= 0.5) == labels).sum().item()
            total += labels.size(0)
        return loss_sum / total, correct / total * 100

    def validate(self):
        self.model.eval()
        loss_sum, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss_sum += loss.item() * labels.size(0)
                correct += ((torch.sigmoid(outputs) >= 0.5) == labels).sum().item()
                total += labels.size(0)
        return loss_sum / total, correct / total * 100

    def save_checkpoint(self):
        """Save model weights in the existing inference-compatible format."""
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.save_path)

    def fit(self):
        history_path = config.OUTPUT_BASE / "training" / self.img_type / "training_history.csv"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
            )
        print(f"{self.img_type}: Train {sum(map(len, self.train_datasets))}, "
              f"Validation {len(self.val_loader.dataset)}, Device {self.device}")
        for _ in range(self.epochs):
            if self.early_stopping.early_stop:
                break
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()
            for key, value in (("train_loss", train_loss), ("train_acc", train_acc),
                               ("val_loss", val_loss), ("val_acc", val_acc)):
                self.history[key].append(value)
            with history_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([
                    len(self.history["train_loss"]),
                    train_loss,
                    train_acc,
                    val_loss,
                    val_acc,
                ])
            print(f"Epoch {len(self.history['train_loss'])}: Train loss {train_loss:.4f}, "
                  f"accuracy {train_acc:.2f}%; Validation loss {val_loss:.4f}, accuracy {val_acc:.2f}%")
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint()
                print(f"Best model saved: {self.save_path}")
            self.early_stopping(val_loss)
            if self.early_stopping.early_stop:
                print("Early stopping triggered.")
                break
        print(f"Training history saved: {history_path}")
        return self.model, self.history

    def plot_history(self):
        plot_history(self.history)

    def evaluate_test(self, root_dir=TEST_DIR, labels_path=TEST_LABELS, *,
                      batch_size=None, output_dir=None, show_plots=True):
        summary, predictions = self._evaluate_dataset(root_dir, labels_path, batch_size,
                                                      output_dir, show_plots)
        self.test_metrics, self.test_predictions = summary, predictions
        return summary

    def _evaluate_dataset(self, root_dir, labels_path, batch_size, output_dir, show_plots):
        """Evaluate the saved checkpoint, then restore the training model state."""
        previous_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
        previous_mode = self.model.training
        try:
            summary, predictions = _evaluate_checkpoint(
                self.save_path, self.img_type, root_dir=root_dir, labels_path=labels_path,
                batch_size=batch_size or self.val_loader.batch_size,
                output_dir=output_dir, show_plots=show_plots,
                device=self.device, model=self.model,
            )
        finally:
            self.model.load_state_dict(previous_state)
            self.model.train(previous_mode)
        return summary, predictions


def evaluate_checkpoint(checkpoint_path, img_type, *, root_dir=TEST_DIR,
                        labels_path=TEST_LABELS, batch_size=16, output_dir=None,
                        show_plots=True, device=None):
    """Evaluate saved AP/LAT/MultiView weights without a trainer or training data."""
    summary, _ = _evaluate_checkpoint(
        checkpoint_path, img_type, root_dir=root_dir, labels_path=labels_path,
        batch_size=batch_size, output_dir=output_dir, show_plots=show_plots,
        device=device,
    )
    return summary


def _evaluate_checkpoint(checkpoint_path, img_type, *, root_dir, labels_path,
                         batch_size, output_dir, show_plots, device, model=None):
    if img_type not in ("AP", "LAT", "MultiView"):
        raise ValueError(f"Unknown view: {img_type}")
    checkpoint_path = Path(checkpoint_path)
    device = torch.device(device if device is not None else
                          "cuda" if torch.cuda.is_available() else "cpu")
    dataset = ClassificationTestDataset(root_dir, img_type, labels_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    output_dir = Path(output_dir) if output_dir is not None else config.EVALUATION_DIR / img_type
    if model is None:
        model = MultiViewResNet50() if img_type == "MultiView" else ResNet50()
    model = model.to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    predictions, labels = {}, []
    loss_sum, total = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            if img_type == "MultiView":
                ap, lat, targets, patient_ids = batch
                logits = model(ap.to(device), lat.to(device))
            else:
                images, targets, patient_ids = batch
                logits = model(images.to(device))
            targets = targets.to(device).float().reshape(-1, 1)
            loss_sum += criterion(logits, targets).item() * targets.size(0)
            total += targets.size(0)
            probabilities = torch.sigmoid(logits).reshape(-1).cpu().tolist()
            for pid, probability, target in zip(patient_ids, probabilities, targets.reshape(-1).cpu().tolist()):
                predictions[pid] = {'GT': int(target), 'pred': int(probability >= 0.5), 'prob': probability * 100}
                labels.append({'ID': pid, 'label': int(target)})
    summary = evaluate_binary_predictions(predictions, labels, output_dir, img_type, loss_sum / total)
    summary['checkpoint'] = str(checkpoint_path)
    if show_plots:
        from IPython.display import Image, display
        for name in ('confusion_matrix', 'roc_auc_curve'):
            path = output_dir / f'{name}_{img_type}.png'
            if path.is_file() and (name != 'roc_auc_curve' or summary['roc_auc'] is not None):
                display(Image(filename=str(path)))
    return summary, predictions


def train_single_view(root_dir, img_type, save_path, **kwargs):
    """Compatibility wrapper around SingleViewTrainer."""
    return SingleViewTrainer(root_dir, img_type, save_path, **kwargs).fit()


def plot_history(history):
    import matplotlib.pyplot as plt

    for metric, label in (("loss", "Loss"), ("acc", "Accuracy (%)")):
        plt.figure(figsize=(10, 6))
        for split in ("train", "val"):
            values = history[f"{split}_{metric}"]
            plt.plot(range(1, len(values) + 1), values, label=split)
        plt.xlabel("Epoch")
        plt.ylabel(label)
        plt.title(f"Training & Validation {label}")
        plt.legend()
        plt.grid(True)
        plt.show()


def load_single_view_backbones(model, ap_model_path, lat_model_path, device):
    """Load trained AP/LAT weights, excluding their single-view classifier."""
    for backbone, path in ((model.resnet1, ap_model_path), (model.resnet2, lat_model_path)):
        state = torch.load(path, map_location=device, weights_only=True)
        state = {key: value for key, value in state.items() if not key.startswith("fc.")}
        backbone.load_state_dict(state, strict=True)
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        for parameter in backbone.layer4.parameters():
            parameter.requires_grad = True


class MultiViewTrainer(SingleViewTrainer):
    """Reuse fit, history, checkpointing and plots; train on AP/LAT pairs.

    Both single-view checkpoint paths are required for the default model.
    A supplied model can omit both paths for custom experiments.
    """

    def __init__(self, root_dir, save_path, ap_model_path=None, lat_model_path=None, *,
                 batch_size=16, epochs=50, lr=1e-3, weight_decay=1e-4,
                 patience=20, split_ratio=0.1, seed=42, device=None, model=None):
        if batch_size < 2:
            raise ValueError("batch_size must be >= 2 for multi-view BatchNorm")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if (ap_model_path is None) != (lat_model_path is None):
            raise ValueError("Provide both AP and LAT checkpoints")
        if model is None and ap_model_path is None:
            raise ValueError("AP and LAT checkpoints are required for the default model")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.img_type = "MultiView"
        self.epochs = epochs
        self.device = torch.device(device if device is not None else
                                   "cuda" if torch.cuda.is_available() else "cpu")
        train = MultiViewTrainingDataset(root_dir, train=True, split_ratio=split_ratio, seed=seed)
        val = MultiViewTrainingDataset(root_dir, train=False, split_ratio=split_ratio, seed=seed)
        if len(train) < 2:
            raise ValueError("Multi-view training needs at least two samples")
        self.train_datasets = [train]
        # BatchNorm1d in the classifier cannot train on a singleton batch.
        self.train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                                       drop_last=len(train) % batch_size == 1)
        self.val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
        self.model = (MultiViewResNet50() if model is None else model).to(self.device)
        if ap_model_path is not None:
            load_single_view_backbones(self.model, ap_model_path, lat_model_path, self.device)
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=lr, weight_decay=weight_decay,
        )
        self.early_stopping = EarlyStopping(patience=patience)
        self.best_val_loss = float("inf")
        self.save_path = Path(save_path)
        self.history = {key: [] for key in ("train_loss", "val_loss", "train_acc", "val_acc")}

    def _run_epoch(self, loader, training):
        self.model.train(training)
        loss_sum, correct, total = 0.0, 0, 0
        with torch.set_grad_enabled(training):
            for ap_images, lat_images, _, _, labels in loader:
                ap_images = ap_images.to(self.device)
                lat_images = lat_images.to(self.device)
                labels = labels.to(self.device).float().reshape(-1, 1)
                if training:
                    self.optimizer.zero_grad()
                outputs = self.model(ap_images, lat_images)
                loss = self.criterion(outputs, labels)
                if training:
                    loss.backward()
                    self.optimizer.step()
                loss_sum += loss.item() * labels.size(0)
                correct += ((torch.sigmoid(outputs) >= 0.5) == labels).sum().item()
                total += labels.size(0)
        return loss_sum / total, correct / total * 100

    def train_epoch(self):
        return self._run_epoch(self.train_loader, training=True)

    def validate(self):
        return self._run_epoch(self.val_loader, training=False)


class BCEDiceLoss(nn.Module):
    """Equal weighting of binary cross entropy and soft Dice loss."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCELoss()

    def forward(self, predictions, targets):
        predictions_flat = predictions.reshape(-1)
        targets_flat = targets.reshape(-1)
        intersection = (predictions_flat * targets_flat).sum()
        dice = (2 * intersection + self.smooth) / (
            predictions_flat.sum() + targets_flat.sum() + self.smooth
        )
        return 0.5 * self.bce(predictions, targets) + 0.5 * (1 - dice)


def _mask_scores(predictions, targets):
    predictions = predictions >= 0.5
    targets = targets >= 0.5
    dims = tuple(range(1, predictions.ndim))
    intersection = (predictions & targets).sum(dim=dims).float()
    union = (predictions | targets).sum(dim=dims).float()
    size = predictions.sum(dim=dims) + targets.sum(dim=dims)
    iou = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
    dice = torch.where(size > 0, 2 * intersection / size.clamp_min(1), 1.0)
    return iou, dice


class MaskingTrainer:
    """Train, validate and evaluate the implant segmentation model."""

    def __init__(self, root_dir, save_path, *, batch_size=8,
                 epochs=100, lr=1e-3, patience=10, train_ratio=0.8,
                 image_size=256, contrast_scale=1.5, dice_smooth=1.0,
                 scheduler_factor=0.5, scheduler_patience=5, seed=42,
                 device=None, model=None, log_dir=None):
        from torch.utils.data import Subset
        from src.data.training_dataset import MaskingTrainingDataset
        from src.model.MaskingModel import MaskingModel

        if batch_size < 1 or epochs < 1:
            raise ValueError("batch_size and epochs must be >= 1")
        if not 0 < train_ratio < 1:
            raise ValueError("train_ratio must be between 0 and 1")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = torch.device(device if device is not None else config.DEVICE)
        self.epochs = epochs
        self.image_size = image_size
        self.contrast_scale = contrast_scale
        self.save_path = Path(save_path)
        self.log_dir = Path(log_dir) if log_dir is not None else config.LOG_DIR / "masking"
        dataset = MaskingTrainingDataset(root_dir, image_size, contrast_scale)
        subjects = sorted({image.parent.name for image, _ in dataset.pairs})
        train_size = int(train_ratio * len(subjects))
        if not 0 < train_size < len(subjects):
            raise ValueError("Both training and validation sets must contain subjects")
        train_subjects = set(subjects[:train_size])
        # Keep both views of each subject in the same split.
        train_indices, val_indices = [], []
        for index, (image, _) in enumerate(dataset.pairs):
            indices = train_indices if image.parent.name in train_subjects else val_indices
            indices.append(index)
        self.train_dataset = Subset(dataset, train_indices)
        self.val_dataset = Subset(dataset, val_indices)
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        self.val_loader = DataLoader(self.val_dataset, batch_size=batch_size, shuffle=False)
        self.model = (MaskingModel() if model is None else model).to(self.device)
        self.criterion = BCEDiceLoss(smooth=dice_smooth)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=scheduler_factor,
            patience=scheduler_patience,
        )
        self.early_stopping = EarlyStopping(patience=patience, delta=0.0)
        self.best_val_loss = float("inf")
        self.history = {key: [] for key in ("train_loss", "val_loss", "train_iou", "val_iou")}
        self._writer = None

    def _run_epoch(self, loader, training):
        self.model.train(training)
        loss_sum, iou_sum, total = 0.0, 0.0, 0
        with torch.set_grad_enabled(training):
            for batch_index, (images, targets) in enumerate(loader):
                images, targets = images.to(self.device), targets.to(self.device)
                if training:
                    self.optimizer.zero_grad()
                predictions = self.model(images)
                loss = self.criterion(predictions, targets)
                if training:
                    loss.backward()
                    self.optimizer.step()
                loss_sum += loss.item() * len(images)
                iou, _ = _mask_scores(predictions.detach(), targets)
                iou_sum += iou.sum().item()
                total += len(images)
                if self._writer is not None and batch_index % 10 == 0:
                    split = "Train" if training else "Val"
                    step = len(self.history["train_loss"]) * len(loader) + batch_index
                    for name, values in (("Input", images), ("Label", targets), ("Output", predictions)):
                        self._writer.add_images(f"{split}/{name}", values.detach().cpu(), step)
        return loss_sum / total, iou_sum / total

    def train_epoch(self):
        return self._run_epoch(self.train_loader, training=True)

    def validate(self):
        return self._run_epoch(self.val_loader, training=False)

    def save_checkpoint(self):
        """Save the dictionary format used by masking inference."""
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "epoch": len(self.history["train_loss"]),
        }, self.save_path)

    def fit(self):
        from torch.utils.tensorboard import SummaryWriter

        history_path = config.OUTPUT_BASE / "training" / "Masking" / "training_history.csv"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["epoch", "train_loss", "train_iou", "val_loss", "val_iou"]
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(fields)
        print(f"Masking: Train {len(self.train_dataset)}, "
              f"Validation {len(self.val_dataset)}, Device {self.device}")
        try:
            with SummaryWriter(log_dir=str(self.log_dir)) as writer:
                self._writer = writer
                for _ in range(self.epochs):
                    if self.early_stopping.early_stop:
                        break
                    train_loss, train_iou = self.train_epoch()
                    val_loss, val_iou = self.validate()
                    for key, value in (("train_loss", train_loss), ("val_loss", val_loss),
                                       ("train_iou", train_iou), ("val_iou", val_iou)):
                        self.history[key].append(value)
                    epoch = len(self.history["train_loss"])
                    self.scheduler.step(val_loss)
                    with history_path.open("a", newline="", encoding="utf-8") as stream:
                        csv.writer(stream).writerow([epoch, train_loss, train_iou, val_loss, val_iou])
                    for key, values in self.history.items():
                        writer.add_scalar(key, values[-1], epoch)
                    print(f"Epoch {epoch}: Train loss {train_loss:.4f}, IoU {train_iou:.4f}; "
                          f"Validation loss {val_loss:.4f}, IoU {val_iou:.4f}")
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint()
                        print(f"Best model saved: {self.save_path}")
                    self.early_stopping(val_loss)
                    if self.early_stopping.early_stop:
                        print("Early stopping triggered.")
                        break
        finally:
            self._writer = None
        print(f"Training history saved: {history_path}")
        return self.model, self.history

    def plot_history(self):
        import matplotlib.pyplot as plt

        for metric, label in (("loss", "Loss"), ("iou", "IoU")):
            plt.figure(figsize=(10, 6))
            for split in ("train", "val"):
                values = self.history[f"{split}_{metric}"]
                plt.plot(range(1, len(values) + 1), values, label=split)
            plt.xlabel("Epoch")
            plt.ylabel(label)
            plt.legend()
            plt.grid(True)
            plt.show()

    def evaluate_test(self, root_dir=None, *, batch_size=None,
                      output_dir=None, prediction_dir=None, show_plots=True):
        """Evaluate every test image with the saved best checkpoint."""
        import json
        from PIL import Image
        from src.data.training_dataset import MaskingTrainingDataset

        root_dir = Path(root_dir) if root_dir is not None else config.MASKING_TEST_DIR
        output_dir = Path(output_dir) if output_dir is not None else config.OUTPUT_BASE / "masking" / "evaluation"
        prediction_dir = Path(prediction_dir) if prediction_dir is not None else config.OUTPUT_BASE / "masking" / "predictions"
        dataset = MaskingTrainingDataset(root_dir, self.image_size, self.contrast_scale)
        loader = DataLoader(dataset, batch_size=batch_size or self.val_loader.batch_size, shuffle=False)
        previous_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
        previous_mode = self.model.training
        samples, loss_sum, offset = {}, 0.0, 0
        example = None
        try:
            checkpoint = torch.load(self.save_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            del checkpoint
            self.model.eval()
            with torch.no_grad():
                for images, targets in loader:
                    images, targets = images.to(self.device), targets.to(self.device)
                    predictions = self.model(images)
                    loss_sum += self.criterion(predictions, targets).item() * len(images)
                    iou, dice = _mask_scores(predictions, targets)
                    for index in range(len(images)):
                        relative = dataset.pairs[offset + index][0].relative_to(dataset.root_dir)
                        subject_id = relative.with_suffix("").as_posix()
                        samples[subject_id] = {"iou": iou[index].item(), "dice": dice[index].item()}
                        destination = prediction_dir / relative.parent / f"{relative.stem}_mask.png"
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        array = (predictions[index, 0].cpu().numpy() * 255).astype(np.uint8)
                        Image.fromarray(array).save(destination)
                    if example is None and show_plots:
                        example = [item[0, 0].detach().cpu().numpy() for item in (images, targets, predictions)]
                    offset += len(images)
        finally:
            self.model.load_state_dict(previous_state)
            self.model.train(previous_mode)
        summary = {
            "samples": len(dataset), "loss": loss_sum / len(dataset),
            "mean_iou": float(np.mean([item["iou"] for item in samples.values()])),
            "mean_dice": float(np.mean([item["dice"] for item in samples.values()])),
            "checkpoint": str(self.save_path),
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        for filename, values in (("metrics.json", summary), ("predictions.json", samples)):
            with (output_dir / filename).open("w", encoding="utf-8") as stream:
                json.dump(values, stream, indent=2, allow_nan=False)
        with (output_dir / "iou_results.txt").open("w", encoding="utf-8") as stream:
            for subject_id, values in samples.items():
                stream.write(f"{subject_id}: {values['iou']:.4f}\n")
            stream.write(f"Mean IoU: {summary['mean_iou']:.4f}\n")
        if example is not None:
            import matplotlib.pyplot as plt
            figure, axes = plt.subplots(1, 3, figsize=(12, 4))
            for axis, title, image in zip(axes, ("Input", "Target", "Prediction"), example):
                axis.imshow(image, cmap="gray")
                axis.set_title(title)
                axis.axis("off")
            figure.tight_layout()
            plt.show()
        self.test_metrics, self.test_predictions = summary, samples
        print(f"Masking test: {summary['samples']} images, loss {summary['loss']:.4f}, "
              f"IoU {summary['mean_iou']:.4f}, Dice {summary['mean_dice']:.4f}")
        return summary
