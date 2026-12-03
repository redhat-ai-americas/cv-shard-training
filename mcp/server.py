#!/usr/bin/env python3
"""RarePlanes aircraft classifier, exposed as MCP tools.

The class rules and the make list live in rareplanes_classes.py, the same
module the training pipeline uses. This server returns that catalog with
each prediction. It does not remember earlier calls.
"""

import base64
import io
import os
import re
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from rareplanes_classes import CLASSES, aircraft_taxonomy, class_profile

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SAMPLES = Path(__file__).resolve().parent / "samples"
SAMPLE_NAME = re.compile(r"^[a-z0-9_]+\.jpg$")
MAX_BATCH = 8
MAX_IMAGE_BYTES = 4 * 1024 * 1024
INFERENCE_URL = os.environ.get(
    "INFERENCE_URL",
    "http://rareplanes-resnet50-predictor.cv-shard-training.svc.cluster.local/v2/models/rareplanes-resnet50/infer",
)

mcp = MCPServer(
    "Aircraft-Classification-Tools",
    instructions=(
        "Classify overhead aircraft crops into the seven RarePlanes classes. "
        "Use classify_aircraft_batch for more than one photo. Each result "
        "includes the class attributes and the makes from the dataset that "
        "fall in that class. The tally covers only the photos in that call. "
        "Add tallies yourself across calls. Call describe_aircraft_classes "
        "for the full catalog, including makes the model excludes."
    ),
)


def sample_file(name):
    if not SAMPLE_NAME.fullmatch(name):
        return None
    path = SAMPLES / name
    if not path.is_file():
        return None
    return path


def open_image(source):
    if source.startswith("sample:"):
        name = source.split(":", 1)[1]
        if not name.endswith(".jpg"):
            name = f"{name}.jpg"
        path = sample_file(name)
        if path is None:
            raise ValueError(f"unknown sample {name}")
        return Image.open(path).convert("RGB")
    if source.startswith("base64:"):
        return image_from_bytes(decode_base64(source.split(":", 1)[1]))
    if source.startswith("data:"):
        _header, _sep, payload = source.partition(",")
        if not payload:
            raise ValueError("data URL has no payload")
        return image_from_bytes(decode_base64(payload))
    if source.startswith(("http://", "https://")):
        marker = "/samples/"
        if marker in source:
            path = sample_file(source.rsplit("/", 1)[-1])
            if path is not None:
                return Image.open(path).convert("RGB")
        response = requests.get(source, timeout=30)
        response.raise_for_status()
        return image_from_bytes(response.content)
    raise ValueError(
        "image must be an http(s) URL, sample:<class>, a data URL, or base64:<jpeg>"
    )


def decode_base64(payload):
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as error:
        raise ValueError("image base64 could not be decoded") from error
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("image is larger than 4MB")
    return raw


def image_from_bytes(raw):
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("image is larger than 4MB")
    return Image.open(io.BytesIO(raw)).convert("RGB")


def source_label(source):
    if source.startswith(("base64:", "data:")):
        return "uploaded-image"
    if len(source) > 180:
        return source[:180]
    return source


def preprocess(image):
    array = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    array = np.transpose(array, (2, 0, 1))
    return np.expand_dims(array, 0)


def classify(image):
    tensor = preprocess(image)
    payload = {
        "inputs": [
            {
                "name": "input",
                "shape": [int(dim) for dim in tensor.shape],
                "datatype": "FP32",
                "data": tensor.reshape(-1).tolist(),
            }
        ]
    }
    response = requests.post(INFERENCE_URL, json=payload, timeout=60)
    response.raise_for_status()
    body = response.json()
    logits = np.asarray(body["outputs"][0]["data"], dtype=np.float32)
    shifted = logits - np.max(logits)
    scores = np.exp(shifted)
    scores = scores / np.sum(scores)
    index = int(np.argmax(scores))
    name = CLASSES[index]
    profile = class_profile(name)
    return {
        "class": name,
        "confidence": round(float(scores[index]), 4),
        "scores": {label: round(float(score), 4) for label, score in zip(CLASSES, scores)},
        "attributes": profile["attributes"],
        "possible_makes": profile["possible_makes"],
    }


def tally_predictions(predictions):
    tally = {name: 0 for name in CLASSES}
    for prediction in predictions:
        tally[prediction["class"]] += 1
    return tally


@mcp.tool()
def describe_aircraft_classes() -> dict:
    """Return the seven classes, their attributes, and the dataset makes in each class.

    Also lists makes the model excludes, such as trijets. No photo is required.
    """
    return aircraft_taxonomy()


@mcp.tool()
def classify_overhead_aircraft(image: str) -> dict:
    """Classify one overhead aircraft crop.

    image is an http(s) URL, sample:<class>, a data URL, or base64:<jpeg>.
    The result includes the class, confidence, attributes, and the makes from
    the dataset that share that class.
    """
    return classify(open_image(image))


@mcp.tool()
def classify_aircraft_batch(images: list[str]) -> dict:
    """Classify up to 8 overhead crops and tally the classes in this call.

    Each entry is an http(s) URL, sample:<class>, a data URL, or base64:<jpeg>.
    The tally counts only these images. This server does not remember earlier calls.
    """
    if not images:
        raise ValueError("images is empty")
    if len(images) > MAX_BATCH:
        raise ValueError(f"send at most {MAX_BATCH} images")
    rows = []
    for index, source in enumerate(images):
        rows.append(
            {
                "index": index,
                "source": source_label(source),
                "prediction": classify(open_image(source)),
            }
        )
    return {
        "count": len(rows),
        "tally": tally_predictions([row["prediction"] for row in rows]),
        "images": rows,
    }


@mcp.custom_route("/healthz", methods=["GET"])
async def health(_request: Request) -> Response:
    return JSONResponse({"status": "ok"})


@mcp.custom_route("/samples/{name}", methods=["GET"])
async def sample_image(request: Request) -> Response:
    path = sample_file(request.path_params["name"])
    if path is None:
        return Response(status_code=404)
    return FileResponse(path)


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=8080,
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
