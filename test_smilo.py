import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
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
        self.assertEqual(app.predict_emotion(None), (None, "No image provided"))
        image, message = app.predict_emotion(Image.new("L", (64, 64)))
        self.assertEqual(image.shape, (64, 64, 3))
        self.assertEqual(message, "No face detected")

    def test_checkpoint(self):
        predictor = app.pipeline.predictor
        label = predictor.predict(np.zeros((48, 48, 3), dtype=np.uint8))
        self.assertIn(label, predictor.classes)
        self.assertEqual(len(predictor.classes), 7)
        self.assertFalse(predictor.model.training)

    def test_largest_face_rgb(self):
        image = np.full((100, 100, 3), [12, 34, 56], dtype=np.uint8)
        with patch.object(app.pipeline, "detector") as detector, patch.object(
            app.pipeline.predictor, "predict", return_value="happy"
        ) as predict:
            detector.detectMultiScale.return_value = [(0, 0, 30, 30), (40, 40, 50, 50)]
            output, message = app.predict_emotion(image)
            np.testing.assert_array_equal(predict.call_args.args[0], image[40:90, 40:90])
            self.assertIn("happy", message)
            self.assertFalse(np.array_equal(output, image))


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
            pipeline.return_value.detect.return_value = None
            self.assertEqual(main.main(), 0)
        cap.release.assert_called_once()
        cleanup.assert_called_once()
