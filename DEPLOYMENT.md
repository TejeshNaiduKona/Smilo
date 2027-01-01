# Smilo runtime guide

## Local CPU inference

Run these commands from the repository root in PowerShell with the project
virtual environment activated. Use trusted local checkpoints only. The MobileNet
command needs the output of Phase 2 training. The CNN command uses the original
bundled weights.

```powershell
python -m pip install -r requirements.txt -r requirements-onnx.txt
python optimize.py --checkpoint runs/mobile/best.pt --output runs/mobile.onnx
python optimize.py --output runs/cnn.onnx
$env:SMILO_ONNX = "runs/mobile.onnx"
python app.py
```

Use [the local studio](http://127.0.0.1:7860) or run `python main.py` for
the desktop interface. Stop the web server with Ctrl+C. Remove the override
with `Remove-Item Env:SMILO_ONNX` before starting the PyTorch version.

| Setting | Default | Purpose |
| --- | --- | --- |
| SMILO_ONNX | unset | ONNX file for both apps, takes precedence over SMILO_CHECKPOINT |
| SMILO_CHECKPOINT | unset | MobileNet PyTorch checkpoint, otherwise original CNN |
| SMILO_THREADS | 2 | ONNX CPU threads |
| SMILO_PORT | 7860 | Port for the local web server and allowed origins |

The local server binds to 127.0.0.1. Keep it on loopback. It has no login or
public API authentication. A GET to `/health` reports readiness and the engine.
WebSocket frames must come from the matching localhost or 127.0.0.1 page.
The server accepts JPEGs up to 3,000,000 bytes and 1600 pixels on either axis.
Idle connections close after 60 seconds. Access logging is disabled. Each
connection keeps separate tracking state and processes one frame at a time.
The app does not write frames to disk. The browser keeps snapshots until cleared.

## CPU measurements

Intel Core i3-1215U, Windows, PyTorch 2.16.0 and ONNX Runtime 1.32.0. Both
engines used two CPU threads. Each run measured 100 repeated single-crop calls
after five warm-ups, using a seeded 48 x 48 RGB input. Times include resizing,
normalization, inference and softmax. Camera capture, face detection, browser
execution and network costs are excluded.

| Model | PyTorch median / p95 (ms) | ONNX median / p95 (ms) | Median speedup |
| --- | ---: | ---: | ---: |
| Original CNN | 34.70 / 40.64 | 18.17 / 19.93 | 1.91x |
| MobileNetV3 Small | 23.00 / 26.40 | 3.79 / 5.03 | 6.07x |

The exporter verifies the graph and compares scores and top labels on three
seeded inputs plus one image per available validation class. All ten labels
matched for both exports. Maximum absolute score differences were below
0.000004. This is a numerical check, not a new accuracy evaluation.
The generated JSON reports sit beside each ONNX file. Use `--threads` and
`--iterations` to repeat the benchmark. Conversion uses the legacy TorchScript
exporter with opset 17 and a dynamic batch dimension. Runtime graph optimization
is enabled. The model stays in float32.

## Static Hugging Face Space

The static edition uses OpenCV.js and ONNX Runtime Web in a dedicated browser
worker. The hosted files include the model, runtime and face detector. A browser
downloads those assets and runs inference locally. Opening the page contacts
the host. Smilo does not upload photos, camera frames or prediction counts.
Canvas resizing can produce scores that differ from Python preprocessing.

After exporting MobileNet, install the pinned browser dependencies with Node.js
and npm. Use a clean output directory.

```powershell
npm ci --prefix space --ignore-scripts
python build_space.py
python -m http.server 7881 --bind 127.0.0.1 --directory runs/space
```

Visit [the static preview](http://127.0.0.1:7881). Test a photo, camera
start and stop, and a snapshot. Check the network panel for static requests
only. Use a recent WebAssembly-capable browser. The first frame loads the
runtime and model. To build with the larger CNN, pass
`--model runs/cnn.onnx --out runs/space-cnn`.

For publication create a Static HTML Space and upload **only the contents of
runs/space** to its root, including README.md. The configuration uses
[Hugging Face's static SDK](https://huggingface.co/docs/hub/spaces-config-reference).
The zip is for transfer. Extract it before uploading. Do not upload the whole
repository or runs directory. Anyone with access to the Space can download the
model. Review redistribution permissions before publishing. Use the direct
HTTPS Space URL if browser permissions prevent camera access in an embedded
view. Verify the hosted page in a fresh browser after deployment.

For rollback, restore the previous static bundle as a unit. For local inference,
remove the ONNX override and restart the original PyTorch app.
