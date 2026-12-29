import argparse
from collections import Counter
import json
import random
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import ColorJitter, GaussianBlur, RandomApply, RandomHorizontalFlip, Compose
from transformers import AutoImageProcessor, AutoModelForImageClassification


REAL_LABEL = 0
FAKE_LABEL = 1
FAKE_TYPES = ("ai_generated", "face_manipulated")
SPLITS = ("train", "validation", "test")
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL = (
    REPOSITORY_ROOT / "Django Application" / "models" / "image_detector"
)
DEFAULT_OUTPUT_DIR = (
    REPOSITORY_ROOT / "Django Application" / "models" / "image_detector_retrained"
)


class SplitImageDataset(Dataset):
    def __init__(self, split_directory, augment=False):
        self.root = Path(split_directory)
        self.images = ImageFolder(str(self.root))
        if set(self.images.classes) != {"fake", "real"}:
            raise ValueError(
                "{0} must contain exactly the 'fake' and 'real' class folders."
                .format(self.root)
            )

        self.augmentation = (
            Compose(
                [
                    RandomHorizontalFlip(),
                    RandomApply(
                        [ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05)],
                        p=0.25,
                    ),
                    RandomApply([GaussianBlur(kernel_size=3)], p=0.1),
                ]
            )
            if augment
            else None
        )
        self.records = []
        self.labels = []
        self.fake_types = []
        self.fake_sources = []

        for image_path, _folder_label in self.images.samples:
            relative_parts = Path(image_path).relative_to(self.root).parts
            class_name = relative_parts[0].lower()
            label = FAKE_LABEL if class_name == "fake" else REAL_LABEL
            fake_type = (
                relative_parts[1].lower()
                if label == FAKE_LABEL and len(relative_parts) > 2
                else "unspecified"
            )
            fake_source = (
                relative_parts[2].lower()
                if label == FAKE_LABEL and len(relative_parts) > 3
                else fake_type
            )
            self.records.append((image_path, label, fake_type, fake_source))
            self.labels.append(label)
            self.fake_types.append(fake_type)
            self.fake_sources.append(fake_source)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_path, label, fake_type, fake_source = self.records[index]
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        if self.augmentation:
            image = self.augmentation(image)
        return image, label, fake_type, fake_source


def load_dataset_splits(dataset_root):
    dataset_root = Path(dataset_root).resolve()
    datasets = {}
    for split_name in SPLITS:
        split_directory = dataset_root / split_name
        if not split_directory.is_dir():
            raise ValueError(
                "Missing dataset split directory: {0}".format(split_directory)
            )

        dataset = SplitImageDataset(
            split_directory,
            augment=split_name == "train",
        )
        label_counts = Counter(dataset.labels)
        if not label_counts[REAL_LABEL] or not label_counts[FAKE_LABEL]:
            raise ValueError(
                "{0} must contain at least one real and one fake image."
                .format(split_name)
            )

        fake_type_counts = Counter(
            fake_type
            for label, fake_type in zip(dataset.labels, dataset.fake_types)
            if label == FAKE_LABEL
        )
        missing_fake_types = set(FAKE_TYPES) - set(fake_type_counts)
        if missing_fake_types:
            raise ValueError(
                "{0} is missing fake image folders: {1}."
                .format(split_name, ", ".join(sorted(missing_fake_types)))
            )
        datasets[split_name] = dataset

    return datasets


def collate_images(batch, image_processor):
    images, labels, fake_types, fake_sources = zip(*batch)
    pixel_values = image_processor(
        images=list(images),
        return_tensors="pt",
    )["pixel_values"]
    return (
        pixel_values,
        torch.tensor(labels, dtype=torch.long),
        list(fake_types),
        list(fake_sources),
    )


def binary_metrics(actual, predicted):
    if not actual:
        raise ValueError("Metrics require at least one labeled image.")
    true_positive = sum(
        target == FAKE_LABEL and prediction == FAKE_LABEL
        for target, prediction in zip(actual, predicted)
    )
    false_positive = sum(
        target == REAL_LABEL and prediction == FAKE_LABEL
        for target, prediction in zip(actual, predicted)
    )
    true_negative = sum(
        target == REAL_LABEL and prediction == REAL_LABEL
        for target, prediction in zip(actual, predicted)
    )
    false_negative = sum(
        target == FAKE_LABEL and prediction == REAL_LABEL
        for target, prediction in zip(actual, predicted)
    )
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    return {
        "count": len(actual),
        "accuracy": (true_positive + true_negative) / len(actual),
        "fake_precision": precision,
        "fake_recall": recall,
        "fake_f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
        "false_real_count": false_negative,
        "false_fake_count": false_positive,
        "true_real_count": true_negative,
        "true_fake_count": true_positive,
    }


def evaluate_model(model, data_loader, device):
    model.eval()
    actual = []
    predicted = []
    fake_types = []
    fake_sources = []
    with torch.inference_mode():
        for pixel_values, labels, batch_fake_types, batch_fake_sources in data_loader:
            logits = model(pixel_values=pixel_values.to(device)).logits
            predictions = logits.argmax(dim=1).cpu().tolist()
            actual.extend(labels.tolist())
            predicted.extend(predictions)
            fake_types.extend(batch_fake_types)
            fake_sources.extend(batch_fake_sources)

    result = {"overall": binary_metrics(actual, predicted), "fake_subgroups": {}}
    for subgroup_name, subgroup_values in (
        ("fake_type", fake_types),
        ("fake_source", fake_sources),
    ):
        subgroup_results = {}
        for subgroup in sorted(set(subgroup_values)):
            indices = [
                index
                for index, value in enumerate(subgroup_values)
                if value == subgroup and actual[index] == FAKE_LABEL
            ]
            if indices:
                subgroup_results[subgroup] = binary_metrics(
                    [actual[index] for index in indices],
                    [predicted[index] for index in indices],
                )
        result["fake_subgroups"][subgroup_name] = subgroup_results
    return result


def make_data_loader(dataset, image_processor, batch_size, num_workers, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=partial(collate_images, image_processor=image_processor),
    )


def train(args):
    if args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0:
        raise ValueError("Epochs, batch size, and patience must be positive.")
    if args.learning_rate <= 0 or args.num_workers < 0:
        raise ValueError("Learning rate must be positive and workers non-negative.")

    base_model_directory = Path(args.base_model_dir).resolve()
    if not base_model_directory.is_dir():
        raise FileNotFoundError(
            "Base image model directory not found: {0}".format(
                base_model_directory
            )
        )
    output_directory = Path(args.output_dir).resolve()
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(
            "Output directory is not empty; choose a new output path: {0}"
            .format(output_directory)
        )

    datasets = load_dataset_splits(args.dataset_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_processor = AutoImageProcessor.from_pretrained(
        str(base_model_directory),
        local_files_only=True,
    )
    data_loaders = {
        split_name: make_data_loader(
            dataset,
            image_processor,
            args.batch_size,
            args.num_workers,
            shuffle=split_name == "train",
        )
        for split_name, dataset in datasets.items()
    }

    label2id = {"Real": REAL_LABEL, "Fake": FAKE_LABEL}
    id2label = {REAL_LABEL: "Real", FAKE_LABEL: "Fake"}
    model = AutoModelForImageClassification.from_pretrained(
        str(base_model_directory),
        local_files_only=True,
        use_safetensors=True,
        num_labels=2,
        label2id=label2id,
        id2label=id2label,
    )
    model.config.problem_type = "single_label_classification"
    model.to(device)

    class_counts = Counter(datasets["train"].labels)
    class_weights = torch.tensor(
        [
            len(datasets["train"]) / (2 * class_counts[label])
            for label in (REAL_LABEL, FAKE_LABEL)
        ],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_validation_score = None
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        sample_count = 0
        for pixel_values, labels, _fake_types, _fake_sources in data_loaders["train"]:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(pixel_values=pixel_values).logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            sample_count += batch_size

        validation = evaluate_model(
            model,
            data_loaders["validation"],
            device,
        )
        metrics = validation["overall"]
        score = (
            metrics["fake_f1"],
            metrics["fake_recall"],
            metrics["accuracy"],
        )
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": total_loss / sample_count,
                    "validation": validation,
                },
                sort_keys=True,
            )
        )

        if best_validation_score is None or score > best_validation_score:
            best_validation_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            model.save_pretrained(str(output_directory))
            image_processor.save_pretrained(str(output_directory))
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    best_model = AutoModelForImageClassification.from_pretrained(
        str(output_directory),
        local_files_only=True,
        use_safetensors=True,
    ).to(device)
    test_metrics = evaluate_model(
        best_model,
        data_loaders["test"],
        device,
    )
    summary = {
        "best_epoch": best_epoch,
        "selected_by": "validation fake F1, then fake recall, then accuracy",
        "training_counts": {
            split_name: {
                "real": dataset.labels.count(REAL_LABEL),
                "fake": dataset.labels.count(FAKE_LABEL),
                "fake_types": dict(
                    Counter(
                        fake_type
                        for label, fake_type in zip(
                            dataset.labels,
                            dataset.fake_types,
                        )
                        if label == FAKE_LABEL
                    )
                ),
            }
            for split_name, dataset in datasets.items()
        },
        "test": test_metrics,
    }
    (output_directory / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"training_summary": summary}, indent=2, sort_keys=True))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune the image detector using labeled real and fake images."
    )
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument(
        "--base-model-dir",
        type=Path,
        default=DEFAULT_BASE_MODEL,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
