import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch.utils.data import TensorDataset

from dataset import partition
from model import EmotionPredictor, mobile_model
from train import extract, fit, metrics, run


class TrainingTests(unittest.TestCase):
    def test_partition(self):
        dataset = SimpleNamespace(classes=["a", "b"], targets=[0]*5 + [1]*6)
        valid, test = partition(dataset)
        self.assertEqual(valid.indices, partition(dataset)[0].indices)
        self.assertFalse(set(valid.indices) & set(test.indices))
        self.assertEqual(sorted(valid.indices + test.indices), list(range(11)))
        self.assertEqual(sum(dataset.targets[i] for i in valid.indices), 3)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for label, offset in (("a", 0), ("b", 10)):
                for i, split in enumerate(("train", "train", "validation", "validation")):
                    path = root / split / label / f"{i}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (48, 48), offset+i).save(path)
            out = root / "output"
            with patch("train.mobile_model", return_value=mobile_model(2)):
                report = run(root, out, epochs=1)
            manifest = json.loads((out / "splits.json").read_text())
            self.assertEqual([len(manifest[k]) for k in ("train", "validation", "test")],
                             [4, 2, 2])
            self.assertEqual(sum(map(sum, report["test"]["confusion_matrix"])), 2)
            self.assertEqual(report, json.loads((out / "metrics.json").read_text()))

    def test_metrics_with_missing_predictions(self):
        result = metrics(torch.tensor([0, 0, 1]), torch.tensor([0, 0, 0]), ["a", "b"])
        self.assertEqual(result["confusion_matrix"], [[2, 0], [1, 0]])
        self.assertEqual(result["recall"], {"a": 1, "b": 0})
        self.assertAlmostEqual(result["macro_f1"], 0.4)
        self.assertAlmostEqual(result["accuracy"], 2/3)

    def test_augmentation_early_stopping_and_reload(self):
        torch.set_num_threads(2)
        net = mobile_model(2)
        data = TensorDataset(torch.rand(4, 3, 96, 96), torch.tensor([0, 1, 0, 0]))
        train = extract(net, data, "cpu", augment=True)
        valid = extract(net, data, "cpu")
        self.assertEqual((len(train), len(valid)), (8, 4))
        self.assertFalse(net.features.training)
        self.assertFalse(any(p.requires_grad for p in net.features.parameters()))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            with patch("train.evaluate", return_value={"macro_f1": 0.4, "accuracy": 0.5}) as ev:
                best = fit(net, ["a", "b"], train, valid, out, "cpu", epochs=9, patience=4)
            self.assertEqual(ev.call_count, 5)
            self.assertEqual(best["epoch"], 1)
            loaded = EmotionPredictor(out / "best.pt")
            self.assertEqual(loaded.classes, ["a", "b"])
            with torch.no_grad():
                images = data.tensors[0]
                torch.testing.assert_close(net(images), loaded.model(images.to(loaded.device)).cpu())
