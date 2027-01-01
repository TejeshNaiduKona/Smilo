"""Export, validate and benchmark the bundled CNN or a trained MobileNet."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

from model import EmotionPredictor
from onnx_backend import OnnxPredictor


def timings(fn, count):
    for _ in range(5):
        fn()
    elapsed = []
    for _ in range(count):
        start = time.perf_counter()
        fn()
        elapsed.append(1000 * (time.perf_counter() - start))
    return dict(median_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)))


def optimize(checkpoint, output, threads, iterations):
    torch.set_num_threads(threads)
    predictor = EmotionPredictor(checkpoint)
    predictor.device = torch.device("cpu")
    predictor.model.cpu().eval()
    size = 96 if checkpoint else 128
    meta = dict(classes=predictor.classes, size=size,
                mean=[0.485, 0.456, 0.406] if checkpoint else [0.5]*3,
                std=[0.229, 0.224, 0.225] if checkpoint else [0.5]*3)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(predictor.model, torch.zeros(2, 3, size, size), str(output),
                      input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    graph = onnx.load(output)
    onnx.helper.set_model_props(graph, {"smilo": json.dumps(meta)})
    onnx.checker.check_model(graph)
    onnx.save(graph, output)
    engine = OnnxPredictor(output, threads)
    rng = np.random.default_rng(42)
    crops = [rng.integers(0, 256, (n, n, 3), dtype=np.uint8) for n in (48, 123, 245)]
    for label in predictor.classes:
        sample = next((Path("data/validation") / label).glob("*.jpg"), None)
        if sample:
            with Image.open(sample) as im:
                crops.append(np.array(im.convert("RGB")))
    ref, actual = predictor.scores(crops), engine.scores(crops)
    np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(actual.argmax(1), ref.argmax(1))
    np.testing.assert_allclose(engine.scores(crops[:1]), ref[:1], atol=1e-4)
    report = dict(threads=threads, iterations=iterations, torch_version=str(torch.__version__),
                  runtime=ort.__version__, samples=len(crops), bytes=output.stat().st_size,
                  max_score_error=float(np.max(np.abs(actual-ref))))
    for name, model in [("torch", predictor), ("onnx", engine)]:
        report[name] = timings(lambda: model.scores(crops[:1]), iterations)
    report["speedup"] = report["torch"]["median_ms"] / report["onnx"]["median_ms"]
    output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=100)
    optimize(**vars(parser.parse_args()))
