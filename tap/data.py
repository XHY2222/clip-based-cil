"""Portable loaders for the exact nine dataset splits used in the paper."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
ImageFile.LOAD_TRUNCATED_IMAGES = True  # Same recoverable-image policy as the experiments.


def image_transform():
    # The actual experimental transform resizes to a square. Do not substitute
    # OpenCLIP's default aspect-preserving resize/center crop.
    return transforms.Compose([
        transforms.Resize((224, 224), transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711)),
    ])


class TaskDataset(Dataset):
    def __init__(self, samples, targets, use_path):
        self.samples, self.targets, self.use_path = samples, targets, use_path
        self.transform = image_transform()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        if self.use_path:
            with open(self.samples[index], "rb") as stream:
                image = Image.open(stream).convert("RGB")
        else:
            image = Image.fromarray(self.samples[index])
        return index, self.transform(image), int(self.targets[index])


class Benchmark:
    def __init__(self, dataset, data_root, data_paths=None):
        self.dataset = dataset
        self.meta = json.loads((ROOT / "metadata/datasets.json").read_text())[dataset]
        self.directory = Path((data_paths or {}).get(dataset, Path(data_root) / self.meta["directory"]))
        self.order = self.meta["class_order"]
        self.names = [self.meta["class_names"][i] for i in self.order]
        self.use_path = dataset != "cifar224"
        self.samples, self.targets = {}, {}
        for split in ("train", "test"):
            if self.use_path:
                record = self.meta["splits"][split]
                content = gzip.decompress((ROOT / record["manifest"]).read_bytes())
                if hashlib.sha256(content).hexdigest() != record["sha256"]:
                    raise ValueError("Split manifest checksum mismatch: " + dataset + "/" + split)
                lines = [line.split("\t", 1) for line in content.decode().splitlines()]
                raw_targets = np.array([int(label) for label, _ in lines])
                samples = np.array([str(self.directory / path) for _, path in lines])
            else:
                # Torchvision expects ROOT/cifar-100-python/{train,test,meta}.
                # Accept both that root and the directory containing these files.
                cifar_root = self.directory
                if not (cifar_root / "cifar-100-python" / "train").is_file():
                    if (cifar_root / "train").is_file() and cifar_root.name == "cifar-100-python":
                        cifar_root = cifar_root.parent
                source = datasets.CIFAR100(str(cifar_root), train=split == "train", download=False)
                samples, raw_targets = source.data, np.array(source.targets)
            lookup = {raw: incremental for incremental, raw in enumerate(self.order)}
            selected = np.isin(raw_targets, self.order)
            self.samples[split] = samples[selected]
            self.targets[split] = np.array([lookup[int(i)] for i in raw_targets[selected]])
            if len(self.targets[split]) != self.meta["splits"][split]["samples"]:
                raise ValueError("Unexpected split size: " + dataset + "/" + split)
            if set(self.targets[split]) != set(range(len(self.order))):
                raise ValueError("Each selected class must occur in both splits.")

    def validate_files(self):
        if self.use_path:
            for split in ("train", "test"):
                for path in self.samples[split]:
                    if not Path(path).is_file():
                        raise FileNotFoundError("Missing split image: " + str(path))
        return {split: len(self.targets[split]) for split in ("train", "test")}

    def task_dataset(self, split, start, end):
        if not 0 <= start < end <= len(self.order):
            raise ValueError("Invalid task class range.")
        # Match the original loader: group by incremental class ID, preserving
        # the original within-class sample order, with shuffle=False.
        targets = self.targets[split]
        indices = np.concatenate([np.flatnonzero(targets == c) for c in range(start, end)])
        return TaskDataset(self.samples[split][indices], targets[indices], self.use_path)
