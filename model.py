import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
from pathlib import Path
from torchvision import transforms, models

import numpy as np
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


class FaceClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 16 * 16, 512)
        self.fc2 = nn.Linear(512, num_classes) 

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 16 * 16)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x



MOBILE_TRANSFORM = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def mobile_model(classes, pretrained=False):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v3_small(weights=weights)
    net.features.requires_grad_(False)
    net.classifier = nn.Sequential(
        nn.BatchNorm1d(576), nn.Dropout(0.25), nn.Linear(576, 256),
        nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, classes)
    )
    return net


class EmotionPredictor:
    def __init__(self, checkpoint=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if checkpoint is None:
            checkpoint = os.getenv("SMILO_CHECKPOINT")
        if checkpoint:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.classes = saved["classes"]
            self.model = mobile_model(len(self.classes))
            self.model.load_state_dict(saved["state"])
            self.model.to(self.device).eval()
            self.transform = MOBILE_TRANSFORM
            return

        with open(BASE_DIR / "classes.pkl", "rb") as f:
            self.classes = pickle.load(f)

        self.model = FaceClassifier(len(self.classes))
        self.model.load_state_dict(
            torch.load(BASE_DIR / "face_classifier.pth", map_location="cpu", weights_only=True)
        )
        self.model.to(self.device).eval()

        self.transform = IMAGE_TRANSFORM

    @torch.inference_mode()
    def scores(self, crops):
        batches = []
        for i in range(0, len(crops), 8):
            images = [self.transform(Image.fromarray(c)) for c in crops[i:i+8]]
            logits = self.model(torch.stack(images).to(self.device))
            batches.append(logits.softmax(1).cpu().numpy())
        return np.concatenate(batches)

    def predict(self, image_np: np.ndarray) -> str:
        return self.classes[self.scores([image_np])[0].argmax()]
