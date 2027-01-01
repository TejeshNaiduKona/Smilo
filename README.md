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
Run a beautifully designed web app powered by Gradio. This interface supports photo uploads and webcam snapshots.
```bash
python app.py
```
*After running, click the local link (e.g. `http://127.0.0.1:XXXX`) in your terminal to open it in your browser.*

### 2. Desktop Application
Run the classic desktop script. This will instantly launch a video window using your webcam feed, drawing tracking boxes and emotion labels on the largest detected face.
```bash
python main.py
```
*Press `q` or click the 'X' button on the video window to quit.*

## 🧠 Model & Architecture

- **Face Detection:** Uses OpenCV's optimized Haar Cascades for rapid and highly-efficient face tracking. 
- **Emotion Recognition:** A custom 3-layer Convolutional Neural Network (CNN) built with PyTorch, trained on 128x128 resolution RGB images.
- **Desktop processing** runs face detection and classification every other frame and reuses the last result in between. Both interfaces select the largest face.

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
