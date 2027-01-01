import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2
from vision import Tracker, annotate
from PIL import Image

import app
import main
from dataset import clean_splits, load_datasets


class DatasetTests(unittest.TestCase):
    def test_clean_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, value in {
                "train/a/1.png": 1, "train/a/2.png": 1,
                "validation/a/3.png": 1, "validation/a/4.png": 2,
                "train/a/5.png": 3, "validation/b/6.png": 3,
                "train/b/7.png": 4, "validation/b/8.png": 5,
            }.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("L", (4, 4), value).save(path)
            splits, conflicts, duplicates = clean_splits(root)
            self.assertEqual({p.stem for p in conflicts}, {"5", "6"})
            self.assertEqual({p.stem for p in duplicates}, {"2", "3"})
            self.assertIn(root / "train/a/1.png", splits["train"])
            train, validation = load_datasets(root)
            self.assertEqual((len(train), len(validation)), (2, 2))
            self.assertEqual(len(list(root.rglob("*.png"))), 8)


class PredictionTests(unittest.TestCase):
    def test_empty_input(self):
        with self.assertRaises(ValueError):
            app.classify(b"", Tracker())
        frame = np.zeros((64, 64, 3), np.uint8)
        self.assertEqual(app.classify(cv2.imencode(".jpg", frame)[1].tobytes(), Tracker()), [])

    def test_checkpoint(self):
        predictor = app.pipeline.predictor
        label = predictor.predict(np.zeros((48, 48, 3), dtype=np.uint8))
        self.assertIn(label, predictor.classes)
        self.assertEqual(len(predictor.classes), 7)
        if hasattr(predictor, "model"):
            self.assertFalse(predictor.model.training)
        scores = predictor.scores([np.zeros((48, 48, 3), dtype=np.uint8)])
        self.assertEqual(scores.shape, (1, 7))
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=5)

    def test_multi_face_rgb(self):
        frame = np.full((100, 100, 3), [12, 34, 56], dtype=np.uint8)
        probs = np.array([[1., 0, 0, 0, 0, 0, 0], [0, 0, 0, .5, .5, 0, 0]])
        with patch.object(app.pipeline, "detector") as detector, patch.object(
            app.pipeline.predictor, "scores", return_value=probs
        ) as scores:
            detector.detectMultiScale.return_value = [(40, 40, 50, 50), (0, 0, 30, 30)]
            faces = app.pipeline.detect(frame)
            crops = scores.call_args.args[0]
            np.testing.assert_array_equal(crops[1], frame[40:90, 40:90, ::-1])
            self.assertEqual([f["label"] for f in faces], ["angry", "uncertain"])
            self.assertEqual(faces[1]["confidence"], .5)
            output = frame.copy()
            annotate(output, faces)
            self.assertFalse(np.array_equal(output, frame))

    def test_smoothing_and_session_isolation(self):
        tracker = Tracker()
        boxes = [[0, 0, 30, 30], [70, 0, 30, 30]]
        labels = ["a", "b"]
        scores = np.eye(2)
        tracker.update(boxes, scores, labels)
        faces = tracker.update(boxes[::-1], scores, labels)
        self.assertEqual([f["id"] for f in faces], [2, 1])
        self.assertAlmostEqual(faces[0]["scores"]["b"], .65)
        self.assertEqual(Tracker().update(boxes, scores, labels)[0]["confidence"], 1.)
        tracker.update([], [], labels)
        self.assertEqual(tracker.update(boxes, scores, labels)[0]["id"], 3)


@patch("main.cv2.destroyAllWindows")
@patch("main.cv2.VideoCapture")
class WebcamTests(unittest.TestCase):
    def test_camera_errors(self, camera, cleanup):
        cap = camera.return_value
        for opened in (False, True):
            cap.isOpened.return_value = opened
            cap.read.return_value = False, None
            with patch("main.FacePipeline"), patch("sys.stderr"):
                self.assertEqual(main.main(), 1)
            cap.release.assert_called_once()
            cleanup.assert_called_once()
            cap.reset_mock()
            cleanup.reset_mock()

    def test_quit(self, camera, cleanup):
        cap = camera.return_value
        cap.read.return_value = True, np.zeros((48, 48, 3), dtype=np.uint8)
        with patch("main.FacePipeline") as pipeline, patch("main.cv2.imshow"), patch(
            "main.cv2.waitKey", return_value=ord("q")
        ):
            pipeline.return_value.detect.return_value = []
            self.assertEqual(main.main(), 0)
        cap.release.assert_called_once()
        cleanup.assert_called_once()
