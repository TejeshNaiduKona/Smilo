"""Portable CPU inference using metadata embedded by optimize.py."""
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image


class OnnxPredictor:
    def __init__(self, path, threads=None):
        config = ort.SessionOptions()
        config.intra_op_num_threads = threads or int(os.getenv("SMILO_THREADS", "2"))
        if config.intra_op_num_threads < 1:
            raise ValueError("SMILO_THREADS must be positive")
        config.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), config, providers=["CPUExecutionProvider"])
        meta = json.loads(self.session.get_modelmeta().custom_metadata_map["smilo"])
        self.classes = meta["classes"]
        self.size = meta["size"]
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.std = np.array(meta["std"], dtype=np.float32)

    def preprocess(self, crop):
        image = Image.fromarray(crop).resize((self.size, self.size), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255
        return ((pixels - self.mean) / self.std).transpose(2, 0, 1)

    def scores(self, crops):
        batches = []
        for i in range(0, len(crops), 8):
            data = np.stack([self.preprocess(c) for c in crops[i:i+8]])
            logits = self.session.run(None, {"images": data})[0]
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            batches.append(exp / exp.sum(axis=1, keepdims=True))
        return np.concatenate(batches)

    def predict(self, image):
        return self.classes[self.scores([image])[0].argmax()]
