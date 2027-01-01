"""Shared face detection and annotation for BGR frames."""
import cv2

from model import EmotionPredictor


class FacePipeline:
    def __init__(self):
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.detector.empty():
            raise RuntimeError("Failed to load Haar cascade")
        self.predictor = EmotionPredictor()

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if not len(faces):
            return None
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        crop = frame[max(y, 0):y+h, max(x, 0):x+w]
        if not crop.size:
            return None
        label = self.predictor.predict(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        return x, y, w, h, label


def annotate(frame, face):
    if face is None:
        return
    x, y, w, h, label = face
    color = (0, 255, 0)
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    cv2.putText(frame, label, (x, max(24, y-10)), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, color, 2)
