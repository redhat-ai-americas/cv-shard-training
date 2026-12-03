#!/usr/bin/env python3
"""Export the fine-tuned RarePlanes checkpoint for OpenVINO Model Server.

The training checkpoint at models/resnet50.pt stays as it is. This writes an
ONNX file in the OpenVINO version layout and one labeled sample crop per class.
"""

import argparse
import json
import tarfile
from pathlib import Path

from rareplanes_classes import CLASSES

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MODEL_DIR_NAME = "rareplanes-resnet50"
SAMPLE_DIR_NAME = "rareplanes-samples"


def find_data_root(explicit=""):
    if explicit:
        root = Path(explicit)
        checkpoint = root / "models" / "resnet50.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"missing checkpoint {checkpoint}")
        return root
    for candidate in (Path("/data"), Path("/opt/app-root/src/data")):
        if (candidate / "models" / "resnet50.pt").is_file():
            return candidate
    raise SystemExit("missing resnet50.pt under /data or /opt/app-root/src/data")


def local_shard_dir(data_root, recorded):
    """Return the shard directory, including when the manifest used /data."""
    recorded = Path(recorded)
    if recorded.is_dir():
        return recorded
    candidate = data_root / "shards" / recorded.name
    if candidate.is_dir():
        return candidate
    raise SystemExit(f"missing shard directory {recorded}")


def model_directory(data_root):
    return data_root / "models" / MODEL_DIR_NAME


def sample_directory(data_root):
    return data_root / "models" / SAMPLE_DIR_NAME


def load_model(checkpoint, classes):
    import torch
    from torchvision import models

    try:
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(checkpoint, map_location="cpu")
    if not isinstance(blob, dict) or "state_dict" not in blob:
        raise SystemExit(f"{checkpoint} is not the training checkpoint")
    saved = list(blob.get("classes") or [])
    if saved != list(classes):
        raise SystemExit(f"checkpoint classes {saved} do not match {list(classes)}")
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model


def export_onnx(model, destination):
    import torch

    destination.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, 224, 224)
    try:
        torch.onnx.export(
            model,
            dummy,
            str(destination),
            dynamo=False,
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
        )
    except TypeError:
        torch.onnx.export(
            model,
            dummy,
            str(destination),
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
        )
    if not destination.is_file() or destination.stat().st_size < 1000:
        raise SystemExit(f"ONNX export did not write {destination}")


def write_metadata(directory, classes):
    payload = {
        "classes": list(classes),
        "input_name": "input",
        "output_name": "output",
        "layout": "NCHW",
        "height": 224,
        "width": 224,
        "mean": list(MEAN),
        "std": list(STD),
        "outputs": "logits",
    }
    path = directory / "model_meta.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def extract_samples(data_root, destination, classes):
    manifest_path = data_root / "shards" / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"missing shard manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shard_dir = local_shard_dir(data_root, manifest["test"]["shard_dir"])
    wanted = set(range(len(classes)))
    found = {}
    for shard_name in manifest["test"]["shards"]:
        if set(found) == wanted:
            break
        with tarfile.open(shard_dir / shard_name, "r") as tar:
            members = {member.name: member for member in tar.getmembers()}
            for name, member in members.items():
                if not name.endswith(".cls"):
                    continue
                class_id = int(tar.extractfile(member).read().decode().strip())
                image = members.get(f"{name[:-4]}.jpg")
                if class_id in wanted and class_id not in found and image is not None:
                    found[class_id] = tar.extractfile(image).read()
    missing = [classes[index] for index in sorted(wanted - set(found))]
    if missing:
        raise SystemExit(f"test shards have no crop for {', '.join(missing)}")
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for class_id in range(len(classes)):
        path = destination / f"{classes[class_id]}.jpg"
        path.write_bytes(found[class_id])
        written.append(path)
    return written


def preprocess(image):
    import torch
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    return transform(image).unsqueeze(0)


def score_samples(model, samples, classes):
    import torch

    expected = {}
    with torch.no_grad():
        for path in samples:
            from PIL import Image

            tensor = preprocess(Image.open(path).convert("RGB"))
            logits = model(tensor)[0].tolist()
            predicted = classes[max(range(len(logits)), key=logits.__getitem__)]
            expected[path.name] = {"class": path.stem, "predicted": predicted, "logits": logits}
            if predicted != path.stem:
                print(f"local mismatch file={path.name} predicted={predicted}", flush=True)
    return expected


def write_expected(destination, expected):
    path = destination / "expected.json"
    path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return path


def export_all(data_root):
    checkpoint = data_root / "models" / "resnet50.pt"
    model = load_model(checkpoint, CLASSES)
    directory = model_directory(data_root)
    onnx_path = directory / "1" / "model.onnx"
    export_onnx(model, onnx_path)
    metadata = write_metadata(directory, CLASSES)
    samples = extract_samples(data_root, sample_directory(data_root), CLASSES)
    expected_path = write_expected(sample_directory(data_root), score_samples(model, samples, CLASSES))
    print(f"onnx={onnx_path} bytes={onnx_path.stat().st_size}", flush=True)
    print(f"metadata={metadata}", flush=True)
    print(f"samples={sample_directory(data_root)} count={len(samples)}", flush=True)
    print(f"expected={expected_path}", flush=True)
    return onnx_path


def check_server(data_root, url):
    import urllib.request

    import numpy as np
    from PIL import Image

    expected_path = sample_directory(data_root) / "expected.json"
    if not expected_path.is_file():
        raise SystemExit(f"missing {expected_path}; run the export first")
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    failures = 0
    for name, row in expected.items():
        tensor = preprocess(Image.open(sample_directory(data_root) / name).convert("RGB"))
        payload = {
            "inputs": [
                {
                    "name": "input",
                    "shape": list(tensor.shape),
                    "datatype": "FP32",
                    "data": tensor.reshape(-1).tolist(),
                }
            ]
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode())
        values = body["outputs"][0]["data"]
        predicted = CLASSES[int(np.argmax(values))]
        local = np.array(row["logits"], dtype=np.float32)
        served = np.array(values, dtype=np.float32)
        gap = float(np.max(np.abs(local - served)))
        print(f"file={name} predicted={predicted} max_abs_diff={gap:.6f}", flush=True)
        if predicted != row["class"] or gap > 1e-2:
            failures += 1
    if failures:
        raise SystemExit(f"{failures} served samples did not match the checkpoint")
    print(f"served_samples={len(expected)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="")
    parser.add_argument("--check", default="", help="KServe v2 infer URL. Skips the export.")
    args = parser.parse_args()
    data_root = find_data_root(args.data_root)
    if args.check:
        check_server(data_root, args.check)
        return
    export_all(data_root)


if __name__ == "__main__":
    main()
