"""Assemble a static Hugging Face Space using only explicit runtime assets."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import cv2
import onnx
import onnxruntime


def build(model, out):
    out.mkdir(parents=True, exist_ok=True)
    modules = Path("space/node_modules")
    graph = onnx.load(model)
    metadata = next(prop.value for prop in graph.metadata_props if prop.key == "smilo")
    html = Path("web/index.html").read_text(encoding="utf-8-sig")
    html = html.replace("<body>", '<body data-engine="browser">')
    html = html.replace('href="/style.css"', 'href="./style.css"').replace('src="/studio.js"', 'src="./studio.js"')
    html = html.replace("Local processing", "In-browser processing")
    runtime = Path(onnxruntime.__file__).parent
    files = {
        "LICENSE-onnxruntime": runtime / "LICENSE",
        "ThirdPartyNotices.txt": runtime / "ThirdPartyNotices.txt",
        "model.onnx": model,
        "README.md": Path("space/README.md"),
        "LICENSE": Path("LICENSE"),
        "faces.xml": Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
        "opencv.js": modules / "@techstark/opencv-js/dist/opencv.js",
        "LICENSE-opencv": modules / "@techstark/opencv-js/LICENSE",
        "inference.js": Path("space/inference.js"),
        "style.css": Path("web/style.css"),
        "studio.js": Path("web/studio.js"),
    }
    for filename in ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        files[filename] = modules / "onnxruntime-web/dist" / filename
    extra = {p.name for p in out.iterdir()} - set(files) - {"index.html", "model.json"}
    if extra:
        raise ValueError(f"Use a clean output directory. Unexpected files: {extra}")
    for name, source in files.items():
        copyfile(source, out / name)
    (out / "index.html").write_text(html, encoding="utf8")
    (out / "model.json").write_text(json.dumps(json.loads(metadata)), encoding="utf8")
    print(f"Built {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/mobile.onnx"))
    parser.add_argument("--out", type=Path, default=Path("runs/space"))
    build(**vars(parser.parse_args()))
