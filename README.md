# Smilo 😃
**Real-Time Emotion Detection powered by PyTorch & OpenCV**

Smilo is a lightweight, deep learning-based application that detects and classifies 7 facial emotions (Angry 😠, Disgust 😐, Fear 😨, Happy 😃, Neutral 🙂, Sad 😔, Surprise 😮) in real-time. It features both a local desktop interface and a beautiful web-based interactive demo!

## 🚀 Getting Started

1. **Clone the repository** and navigate into the project directory:
   ```bash
   git clone <repository-url>
   cd Smilo
   ```

2. **Install the required dependencies**:
   ```bash
   python -m pip install -r requirements.txt
   ```

Use a fresh virtual environment. If upgrading an existing environment, uninstall
`opencv-python-headless` first and reinstall `opencv-python` for desktop window support.

## 🎮 How to Use

Smilo offers two distinct ways to interact with the emotion detection model:

### 1. Web Interface (Recommended)
Run the local FastAPI server from the project root.

```bash
python app.py
```

Open [Smilo](http://127.0.0.1:7860) in your browser. Press Ctrl+C in the
terminal to shut down the server.

- **Start camera** requests camera access and analyzes live frames. **Stop camera**
  releases the camera and clears the display. **Snapshot** releases the camera
  and keeps the last analyzed frame visible until you clear or replace it.
- **Upload photo** processes one image. When multiple faces appear, select a
  face number to see its scores. The selected box is mint green.
- **Count live predictions** counts each face per analyzed frame, including
  uncertain results. Counts remain in browser memory across camera restarts.
  Reset, disable counting or reload to clear them. They do not count unique people.

Frames travel to the local server through a WebSocket. Smilo does not save images
or video to disk. The server listens only on the loopback address.

### 2. Desktop application

```bash
python main.py
```

The desktop window shows a box, expression and score for each detected face.
Press `q` or close the window to release the webcam.

## Interpreting results

OpenCV detects frontal faces. The original CNN is the default classifier.
Both interfaces smooth live scores using 35% current and 65% previous scores
when boxes overlap. Desktop detection runs every other frame. Face numbers
are temporary and may change after motion, occlusion or missed detections.

Scores are softmax outputs, not calibrated probabilities. A top score below
55% displays as uncertain. This cutoff is a display heuristic. Facial
expressions cannot establish a person's feelings or intentions.

## Optimized inference and deployment

See the [runtime guide](DEPLOYMENT.md) for ONNX export, CPU benchmarks,
local settings and the browser-only Hugging Face Spaces build.

## Dataset and training

Run `python dataset.py` from the project root to check the cleaned split sizes.
The original images stay intact. SHA-256 groups byte-identical files.
All files in groups with conflicting labels are excluded. The loader keeps
one file per consistent group, preferring the training copy. Re-encoded
images and repeated identities may still overlap.

### Train MobileNetV3 Small

From the repository root, use the project environment to run the trainer or
open `Train_model.ipynb` with a Jupyter kernel in the same environment.

```powershell
.\.venv\Scripts\python.exe train.py --epochs 30 --patience 6 --output runs/mobile
```

The first run downloads ImageNet weights through Torchvision. The trainer
uses CUDA when available. It freezes the backbone and extracts features
once for each training image and its horizontal flip. Inputs are resized
to 96 x 96 and normalized with ImageNet statistics. Only the classifier
is trained, using AdamW and inverse square root class weights.

The 27,503 cleaned training images produce 55,006 training examples.
A fixed, per-class shuffle (seed 42) divides the cleaned validation folder
into 3,236 validation and 3,238 test images. The test images stay out of
training, scheduling and checkpoint selection. This is an internal holdout
from previously evaluated data. It cannot establish performance on new
subjects or independently collected data.

Validation macro F1 determines the best checkpoint. Three consecutive
epochs without improvement reduce the learning rate by a factor of 0.4.
Six by default stop training. Use a different output directory to keep
previous results. Each run writes the following files.

- `splits.json` lists image paths for each split.
- `history.json` records training loss, learning rate and validation metrics.
- `best.pt` contains the best MobileNet weights, class names and epoch.
- `metrics.json` includes test accuracy, macro F1, per-class recall and
  confusion matrices for MobileNet and the original CNN. Rows are true
  labels and columns are predictions, in the listed class order.

### Phase 2 results

The CPU run stopped at epoch 27 and restored epoch 21. On the same 3,238
held-out images, MobileNet reached 50.96% accuracy and 49.86% macro F1.
The original CNN reached 50.46% accuracy and 45.81% macro F1. The accuracy
difference was 16 images. Disgust recall is based on only 41 examples.

| Expression | CNN recall | MobileNet recall |
|---|---:|---:|
| angry | 31.32% | 37.81% |
| disgust | 26.83% | 53.66% |
| fear | 37.20% | 33.70% |
| happy | 79.34% | 67.58% |
| neutral | 46.53% | 51.44% |
| sad | 36.16% | 41.88% |
| surprise | 51.76% | 64.08% |

### Choose a checkpoint

The original CNN remains the default. To try the trained model in either
interface, set the checkpoint path for the current PowerShell session.

```powershell
$env:SMILO_CHECKPOINT = "runs/mobile/best.pt"
.\.venv\Scripts\python.exe app.py
# After stopping the app, return to the original CNN
Remove-Item Env:SMILO_CHECKPOINT
```

## Tests

Run `python -m unittest -v` from the project root. The tests load the bundled
checkpoint and simulate the webcam and display.

## Notes
Ensure you have adequate lighting and a clear, frontal view of your face for the most accurate predictions!

## License
See the LICENSE file for details.
