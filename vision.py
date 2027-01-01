"""Multi-face expression scoring and short-lived, per-camera smoothing."""
import os
from threading import Lock

import cv2

THRESHOLD = 0.55


def overlap(a, b):
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x+w, u+s)-max(x, u)) * max(0, min(y+h, v+t)-max(y, v))
    return area / (w*h + s*t - area)


class Tracker:
    def __init__(self):
        self.previous = {}
        self.next_id = 1

    def update(self, boxes, scores, classes):
        # Match strong overlaps first, using each previous box at most once.
        pairs = sorted(((overlap(box, old), i, key)
                        for i, box in enumerate(boxes)
                        for key, (old, _) in self.previous.items()), reverse=True)
        matches = {}
        for iou, i, key in pairs:
            if iou >= 0.3 and i not in matches and key not in matches.values():
                matches[i] = key

        current, faces = {}, []
        for i, (box, probs) in enumerate(zip(boxes, scores)):
            if i in matches:
                key = matches[i]
                probs = 0.65 * self.previous[key][1] + 0.35 * probs
            else:
                key = self.next_id
                self.next_id += 1
            current[key] = (box, probs)
            top = int(probs.argmax())
            confidence = float(probs[top])
            faces.append(dict(id=key, box=box, scores=dict(zip(classes, probs.tolist())),
                              confidence=confidence,
                              label=classes[top] if confidence >= THRESHOLD else "uncertain"))
        self.previous = current
        return faces


class FacePipeline:
    def __init__(self):
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.detector.empty():
            raise RuntimeError("Failed to load Haar cascade")
        path = os.getenv("SMILO_ONNX")
        if path:
            from onnx_backend import OnnxPredictor
            self.predictor = OnnxPredictor(path)
        else:
            from model import EmotionPredictor
            self.predictor = EmotionPredictor()
        self.lock = Lock()

    def detect(self, frame, tracker=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        with self.lock:
            detected = self.detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            boxes = sorted([list(map(int, box)) for box in detected])
            crops = [cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
                     for x, y, w, h in boxes]
            scores = self.predictor.scores(crops) if crops else []
        return (tracker or Tracker()).update(boxes, scores, self.predictor.classes)


def annotate(frame, faces):
    for face in faces:
        x, y, w, h = face["box"]
        color = (102, 213, 255) if face["label"] == "uncertain" else (190, 245, 104)
        text = f"#{face['id']} {face['label']} {face['confidence']:.0%}"
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        left, top = max(0, min(x, frame.shape[1]-width-10)), max(y-23, 0)
        cv2.rectangle(frame, (left, top), (left+width+10, top+23), color, -1)
        cv2.putText(frame, text, (left+5, top+16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (32, 26, 22), 1, cv2.LINE_AA)
