"""Build reproducible, disjoint ImageFolder datasets without changing raw files."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import is_image_file


def clean_splits(root="data"):
    root = Path(root)
    splits = {"train": set(), "validation": set()}
    groups = defaultdict(list)
    for split in splits:
        for path in sorted((root / split).glob("*/*")):
            if path.is_file() and is_image_file(str(path)):
                groups[sha256(path.read_bytes()).digest()].append((split, path))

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


if __name__ == "__main__":
    for dataset in load_datasets():
        print(dataset.root, len(dataset), dataset.classes)
