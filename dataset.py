"""Build reproducible, disjoint ImageFolder datasets without changing raw files."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import random
from torch.utils.data import Subset
from hashlib import sha256
from pathlib import Path

from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import is_image_file


def clean_splits(root="data"):
    root = Path(root)
    splits = {"train": set(), "validation": set()}
    groups = defaultdict(list)
    files = [(split, path) for split in splits
             for path in sorted((root / split).glob("*/*"))
             if is_image_file(str(path)) and path.is_file()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = pool.map(lambda item: sha256(item[1].read_bytes()).digest(), files)
        for digest, item in zip(hashes, files):
            groups[digest].append(item)

    conflicts = []
    duplicates = []
    for copies in groups.values():
        if len({path.parent.name for _, path in copies}) > 1:
            conflicts.extend(path for _, path in copies)
            continue
        # Training comes first so previously seen data cannot enter validation.
        split, path = copies[0]
        splits[split].add(path)
        duplicates.extend(path for _, path in copies[1:])
    return splits, conflicts, duplicates


def load_datasets(root="data", transform=None):
    splits, conflicts, duplicates = clean_splits(root)
    print(f"Excluded {len(conflicts)} conflicting files and {len(duplicates)} duplicates.")
    train, validation = [
        ImageFolder(Path(root) / split, transform=transform,
                    is_valid_file=lambda name, allowed=paths: Path(name) in allowed)
        for split, paths in splits.items()
    ]
    if train.class_to_idx != validation.class_to_idx:
        raise ValueError("Training and validation classes differ")
    return train, validation


def partition(dataset):
    """Reserve half of each cleaned validation class for final evaluation."""
    rng = random.Random(42)
    validation, test = [], []
    for label in range(len(dataset.classes)):
        indices = [i for i, y in enumerate(dataset.targets) if y == label]
        if len(indices) < 2:
            raise ValueError("Each class needs at least two held-out images")
        rng.shuffle(indices)
        midpoint = len(indices) // 2
        validation.extend(indices[:midpoint])
        test.extend(indices[midpoint:])
    return Subset(dataset, validation), Subset(dataset, test)


if __name__ == "__main__":
    for dataset in load_datasets():
        print(dataset.root, len(dataset), dataset.classes)
