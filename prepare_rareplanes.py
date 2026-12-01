#!/usr/bin/env python3
"""Download RarePlanes synthetic train images and write a balanced 224px set.

The script keeps 5,000 train crops and 500 held-out crops for each of the seven
classes. Crops from one source image stay in the same split. A stamp file lets
the next pipeline run skip the download.
"""

import argparse
import io
import json
import os
import random
import ssl
import tarfile
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

from rareplanes_classes import CLASSES, RULES, classify_make, interior_box

BUCKET = "https://rareplanes-public.s3.us-west-2.amazonaws.com"
XML_PREFIX = "synthetic/train/xmls/"
IMAGE_PREFIX = "synthetic/train/images/"
WEIGHTS_URL = "https://download.pytorch.org/models/resnet50-0676ba61.pth"
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
TRAIN_CAP = 5000
TEST_CAP = 500
MINIMUM_KEPT = 5500
SEED = 17
CANVAS = 224
MARGIN = 0.15
IMAGES_PER_SHARD = 2000
MIN_SHARDS = 2
WEIGHT_BYTES = 80_000_000
_SSL_CONTEXTS = None
_SSL_LOCK = threading.Lock()


class DownloadError(Exception):
    pass


def _cert_error(exc):
    text = str(exc).lower()
    return "certificate" in text or "ssl" in text or "tls" in text


def ssl_contexts():
    """Inherit the pod CA, and also build a context from the public roots.

    Pipeline pods set SSL_CERT_FILE to the in-cluster CA. OpenSSL then ignores
    the public roots, so S3 is tried with that CA first and the public roots second.
    """
    global _SSL_CONTEXTS
    if _SSL_CONTEXTS is not None:
        return _SSL_CONTEXTS
    with _SSL_LOCK:
        if _SSL_CONTEXTS is not None:
            return _SSL_CONTEXTS
        inherited = ssl.create_default_context()
        backup = os.environ.pop("SSL_CERT_FILE", None)
        try:
            public = ssl.create_default_context()
        finally:
            if backup is not None:
                os.environ["SSL_CERT_FILE"] = backup
        _SSL_CONTEXTS = (inherited, public)
        return _SSL_CONTEXTS


def fetch(url, tries=5, timeout=120):
    last = None
    for context in ssl_contexts():
        for attempt in range(tries):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "cv-shard-training"})
                with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
                    return response.read()
            except Exception as exc:
                last = exc
                if _cert_error(exc):
                    break
                time.sleep(0.5 * (attempt + 1))
        if last is not None and not _cert_error(last):
            break
    raise DownloadError(f"GET {url} failed: {last}")


def list_keys(prefix):
    token = None
    keys = []
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefix}&max-keys=1000"
        if token:
            url += "&continuation-token=" + quote(token, safe="")
        root = ET.fromstring(fetch(url))
        keys.extend(node.find(S3_NS + "Key").text for node in root.findall(S3_NS + "Contents"))
        if root.find(S3_NS + "IsTruncated").text != "true":
            return keys
        token = root.find(S3_NS + "NextContinuationToken").text


def make_of(obj):
    category3 = obj.findtext("category3") or ""
    category4 = obj.findtext("category4") or ""
    if not category3:
        return ""
    if not category4:
        return category3
    return category3 + "_" + category4


def parse_xml(blob):
    """Return kept boxes plus raw/kept/excluded/unknown counters for one image."""
    root = ET.fromstring(blob)
    width = int(float(root.findtext("image_resolution/width")))
    height = int(float(root.findtext("image_resolution/height")))
    boxes = []
    raw = Counter()
    kept = Counter()
    excluded = 0
    unknown = 0
    for obj in root.findall("object"):
        if obj.findtext("category0") != "Airplane":
            continue
        box = obj.find("bndbox2D")
        if box is None:
            continue
        label = classify_make(make_of(obj))
        if label == "unknown":
            unknown += 1
            continue
        if label == "excluded":
            excluded += 1
            continue
        raw[label] += 1
        xmin = int(float(box.findtext("xmin")))
        ymin = int(float(box.findtext("ymin")))
        xmax = int(float(box.findtext("xmax")))
        ymax = int(float(box.findtext("ymax")))
        if not interior_box(xmin, ymin, xmax, ymax, width, height):
            continue
        kept[label] += 1
        boxes.append(
            {
                "class_id": CLASSES.index(label),
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            }
        )
    return boxes, raw, kept, excluded, unknown


def select_splits(images, class_count, train_cap, test_cap, seed, class_names=None):
    """Assign whole images to one split, then cap the crops in each class.

    The rarest class is filled first. An image moves to the held-out split only
    when every class on that image still has train_cap boxes left over.
    """
    if train_cap < 1 or test_cap < 1:
        raise SystemExit("train and held-out caps must be at least 1")
    if class_count < 1:
        raise SystemExit("need at least one class")
    rng = random.Random(seed)
    images = list(images)
    rng.shuffle(images)
    totals = [0] * class_count
    per_image = []
    for image in images:
        counts = [0] * class_count
        for box in image["boxes"]:
            counts[box["class_id"]] += 1
            totals[box["class_id"]] += 1
        per_image.append(counts)

    def label(index):
        if class_names and index < len(class_names):
            return class_names[index]
        return str(index)

    order = sorted(range(class_count), key=lambda index: (totals[index], index))
    assigned = [None] * len(images)
    test_have = [0] * class_count
    train_have = [0] * class_count

    for class_id in order:
        for index, counts in enumerate(per_image):
            if test_have[class_id] >= test_cap:
                break
            if assigned[index] is not None or counts[class_id] == 0:
                continue
            starved = False
            for other, count in enumerate(counts):
                if count and totals[other] - test_have[other] - count < train_cap:
                    starved = True
                    break
            if starved:
                continue
            assigned[index] = "test"
            for other, count in enumerate(counts):
                test_have[other] += count

    short_test = [label(index) for index, count in enumerate(test_have) if count < test_cap]
    if short_test:
        raise SystemExit(
            f"held-out images cannot cover {', '.join(short_test)}; have {test_have}"
        )

    for class_id in order:
        for index, counts in enumerate(per_image):
            if train_have[class_id] >= train_cap:
                break
            if assigned[index] is not None or counts[class_id] == 0:
                continue
            assigned[index] = "train"
            for other, count in enumerate(counts):
                train_have[other] += count

    short_train = [label(index) for index, count in enumerate(train_have) if count < train_cap]
    if short_train:
        raise SystemExit(
            f"train images cannot cover {', '.join(short_train)}; have {train_have}"
        )

    def take(split_name, cap):
        grouped = [[] for _ in range(class_count)]
        for image, role in zip(images, assigned):
            if role != split_name:
                continue
            for box in image["boxes"]:
                grouped[box["class_id"]].append(
                    {
                        "stem": image["stem"],
                        "class_id": box["class_id"],
                        "xmin": box["xmin"],
                        "ymin": box["ymin"],
                        "xmax": box["xmax"],
                        "ymax": box["ymax"],
                    }
                )
        chosen = []
        for rows in grouped:
            rng.shuffle(rows)
            chosen.extend(rows[:cap])
        rng.shuffle(chosen)
        return chosen

    return take("train", train_cap), take("test", test_cap)


def require_kept(kept, minimum):
    kept = Counter(kept)
    short = [name for name in CLASSES if kept[name] < minimum]
    if short:
        detail = ", ".join(f"{name}={kept[name]}" for name in CLASSES)
        raise SystemExit(
            f"need at least {minimum} usable boxes in each class, short {', '.join(short)}. {detail}"
        )


def print_counts(raw, kept, excluded, unknown):
    print("class\traw\tkept", flush=True)
    for name in CLASSES:
        print(f"{name}\t{raw[name]}\t{kept[name]}", flush=True)
    print(f"excluded\t{excluded}", flush=True)
    print(f"unknown\t{unknown}", flush=True)


def selection_payload(config, raw, kept, excluded, unknown, train_samples, test_samples):
    return {
        "rules": RULES,
        "seed": config["seed"],
        "train_per_class": config["train_per_class"],
        "test_per_class": config["test_per_class"],
        "minimum_kept": config["minimum_kept"],
        "classes": list(CLASSES),
        "raw": {name: int(raw[name]) for name in CLASSES},
        "kept": {name: int(kept[name]) for name in CLASSES},
        "excluded": int(excluded),
        "unknown": int(unknown),
        "train": train_samples,
        "test": test_samples,
    }


def selection_matches(payload, config):
    return (
        isinstance(payload, dict)
        and payload.get("rules") == RULES
        and payload.get("seed") == config["seed"]
        and payload.get("train_per_class") == config["train_per_class"]
        and payload.get("test_per_class") == config["test_per_class"]
        and payload.get("minimum_kept") == config["minimum_kept"]
        and payload.get("classes") == list(CLASSES)
        and isinstance(payload.get("train"), list)
        and isinstance(payload.get("test"), list)
    )


def load_selection(path, config):
    target = Path(path)
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not selection_matches(payload, config):
        return None
    return payload


def index_images(keys):
    raw = Counter()
    kept = Counter()
    excluded = 0
    unknown = 0
    images = []
    done = 0
    failed = []

    def one(key):
        stem = Path(key).stem
        blob = fetch(f"{BUCKET}/{quote(key, safe='/')}")
        boxes, one_raw, one_kept, one_excluded, one_unknown = parse_xml(blob)
        return stem, boxes, one_raw, one_kept, one_excluded, one_unknown

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(one, key) for key in keys]
        for future in as_completed(futures):
            done += 1
            try:
                stem, boxes, one_raw, one_kept, one_excluded, one_unknown = future.result()
            except Exception as exc:
                failed.append(str(exc))
                if len(failed) >= 5:
                    raise SystemExit(f"XML downloads failed, first errors: {failed}") from exc
                continue
            raw.update(one_raw)
            kept.update(one_kept)
            excluded += one_excluded
            unknown += one_unknown
            if boxes:
                images.append({"stem": stem, "boxes": boxes})
            if done % 2000 == 0 or done == len(keys):
                print(f"parsed_xml {done}/{len(keys)}", flush=True)
    if failed:
        raise SystemExit(f"XML downloads failed, first errors: {failed}")
    return images, raw, kept, excluded, unknown


def crop_jpeg(image, box, margin=MARGIN, size=CANVAS):
    from PIL import Image

    width = max(1, box["xmax"] - box["xmin"])
    height = max(1, box["ymax"] - box["ymin"])
    left = box["xmin"] - margin * width
    top = box["ymin"] - margin * height
    right = box["xmax"] + margin * width
    bottom = box["ymax"] + margin * height
    side = max(right - left, bottom - top)
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    half = side / 2
    side_px = max(1, int(round(side)))
    src_left = int(round(center_x - half))
    src_top = int(round(center_y - half))
    canvas = Image.new("RGB", (side_px, side_px), (0, 0, 0))
    image_width, image_height = image.size
    crop_left = max(0, src_left)
    crop_top = max(0, src_top)
    crop_right = min(image_width, src_left + side_px)
    crop_bottom = min(image_height, src_top + side_px)
    if crop_right > crop_left and crop_bottom > crop_top:
        patch = image.crop((crop_left, crop_top, crop_right, crop_bottom))
        canvas.paste(patch, (crop_left - src_left, crop_top - src_top))
    resized = canvas.resize((size, size), Image.BILINEAR)
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def attach_jpegs(samples):
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample["stem"], []).append(sample)
    stems = list(grouped)
    done = 0

    def work(stem):
        from PIL import Image

        blob = fetch(f"{BUCKET}/{IMAGE_PREFIX}{quote(stem)}.png", timeout=180)
        with Image.open(io.BytesIO(blob)) as image:
            rgb = image.convert("RGB")
            return [(sample, crop_jpeg(rgb, sample)) for sample in grouped[stem]]

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(work, stem): stem for stem in stems}
        for future in as_completed(futures):
            done += 1
            stem = futures[future]
            try:
                crops = future.result()
            except Exception as exc:
                raise SystemExit(f"image {stem} failed: {exc}") from exc
            for sample, blob in crops:
                sample["jpeg"] = blob
            if done % 100 == 0 or done == len(stems):
                print(f"cropped {done}/{len(stems)}", flush=True)


def write_preview(samples, path):
    from PIL import Image

    thumbs = {name: [] for name in CLASSES}
    for sample in samples:
        name = CLASSES[sample["class_id"]]
        if len(thumbs[name]) < 4 and sample.get("jpeg"):
            thumbs[name].append(sample["jpeg"])
    width = 4 * CANVAS
    height = len(CLASSES) * CANVAS
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    for row, name in enumerate(CLASSES):
        for col, blob in enumerate(thumbs[name]):
            with Image.open(io.BytesIO(blob)) as thumb:
                sheet.paste(thumb.convert("RGB"), (col * CANVAS, row * CANVAS))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, format="JPEG", quality=85)
    print(f"preview={target}", flush=True)


def even_shard_layout(n_images, images_per_shard, world_size=2):
    """Return equal shard size, shard count, and images kept.

    Both trainers must run the same number of steps. The shard count is a
    multiple of the GPU count, and every shard has the same number of images.
    """
    if n_images < world_size:
        raise SystemExit(f"need at least {world_size} images to build shards, found {n_images}")
    kept = n_images - (n_images % world_size)
    per_shard = min(images_per_shard, kept // world_size)
    while per_shard > 0 and not (
        kept % per_shard == 0 and (kept // per_shard) % world_size == 0
    ):
        per_shard -= 1
    if per_shard < 1:
        raise SystemExit(f"cannot split {n_images} images across {world_size} GPUs")
    return per_shard, kept // per_shard, kept


def write_tar(path, batch):
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
        for key, class_id, blob in batch:
            info = tarfile.TarInfo(f"{key}.jpg")
            info.size = len(blob)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(blob))
            payload = f"{class_id}\n".encode()
            label = tarfile.TarInfo(f"{key}.cls")
            label.size = len(payload)
            label.mode = 0o644
            tar.addfile(label, io.BytesIO(payload))


def write_split(samples, destination, images_per_shard):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for old in destination.glob("shard-*.tar"):
        old.unlink()
    per_shard, _n_shards, kept = even_shard_layout(len(samples), images_per_shard)
    if kept < len(samples):
        print(f"dropping {len(samples) - kept} images so both GPUs see the same count", flush=True)
        samples = samples[:kept]
    names = []
    total_bytes = 0
    for shard_index, start in enumerate(range(0, len(samples), per_shard)):
        chunk = samples[start : start + per_shard]
        batch = []
        for offset, sample in enumerate(chunk):
            if "jpeg" not in sample:
                raise SystemExit(f"missing crop for {sample['stem']}")
            batch.append((f"{start + offset:06d}", int(sample["class_id"]), sample["jpeg"]))
        name = f"shard-{shard_index:06d}.tar"
        path = destination / name
        write_tar(path, batch)
        size = path.stat().st_size
        total_bytes += size
        names.append(name)
        print(f"wrote {destination.name}/{name} images={len(batch)} bytes={size}", flush=True)
    if len(names) < MIN_SHARDS:
        raise SystemExit(f"{destination} has {len(names)} shards; each trainer node needs one")
    return {
        "shard_dir": str(destination),
        "image_count": len(samples),
        "shard_count": len(names),
        "shards": names,
        "images_per_shard": per_shard,
        "bytes": total_bytes,
    }


def count_split(samples):
    totals = Counter(CLASSES[sample["class_id"]] for sample in samples)
    return {name: int(totals[name]) for name in CLASSES}


def build_manifest(shard_dir, train, test, train_samples, test_samples, config):
    train_counts = count_split(train_samples)
    test_counts = count_split(test_samples)
    return {
        "dataset": "RarePlanes synthetic",
        "license": "CC BY-SA 4.0",
        "source": "s3://rareplanes-public/synthetic/train/",
        "rules": RULES,
        "manifest_path": str(Path(shard_dir) / "manifest.json"),
        "classes": list(CLASSES),
        "num_classes": len(CLASSES),
        "split_seed": config["seed"],
        "train_per_class": config["train_per_class"],
        "test_per_class": config["test_per_class"],
        "image_count": len(train_samples) + len(test_samples),
        "bytes": train["bytes"] + test["bytes"],
        "images_per_shard": config["images_per_shard"],
        "class_counts": {
            name: {"train": train_counts[name], "test": test_counts[name]} for name in CLASSES
        },
        "train": train,
        "test": test,
    }


def artifact_file(path, filename):
    target = Path(path)
    if target.exists() and target.is_dir():
        target = target / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_json(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    return text


def weights_ready(path, minimum_bytes=None):
    if minimum_bytes is None:
        minimum_bytes = WEIGHT_BYTES
    target = Path(path)
    return target.is_file() and target.stat().st_size >= minimum_bytes


def ensure_weights(path):
    target = Path(path)
    if weights_ready(target):
        print(f"weights_ready={target}", flush=True)
        return
    print(f"downloading ImageNet ResNet-50 weights to {target}", flush=True)
    blob = fetch(WEIGHTS_URL, timeout=300)
    if len(blob) < WEIGHT_BYTES:
        raise SystemExit(f"weights download is only {len(blob)} bytes")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    partial.write_bytes(blob)
    partial.replace(target)
    print(f"weights_bytes={target.stat().st_size}", flush=True)


def stamp_matches(payload, config):
    return (
        isinstance(payload, dict)
        and payload.get("rules") == RULES
        and payload.get("seed") == config["seed"]
        and payload.get("train_per_class") == config["train_per_class"]
        and payload.get("test_per_class") == config["test_per_class"]
        and payload.get("classes") == list(CLASSES)
        and payload.get("shard_dir") == config["shard_dir"]
        and payload.get("weights") == config["weights"]
    )


def layout_ready(manifest_path, weights_path):
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file() or not weights_ready(weights_path):
        return False
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    for split in ("train", "test"):
        section = manifest.get(split) or {}
        root = section.get("shard_dir")
        names = section.get("shards") or []
        if not root or not names:
            return False
        for name in names:
            if not (Path(root) / name).is_file():
                return False
    return True


def read_stamp(path):
    target = Path(path)
    if not target.is_file():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def publish_manifest(manifest, shard_dir, manifest_path):
    text = json.dumps(manifest, indent=2) + "\n"
    pvc_path = Path(shard_dir) / "manifest.json"
    pvc_path.parent.mkdir(parents=True, exist_ok=True)
    pvc_path.write_text(text, encoding="utf-8")
    artifact_file(manifest_path, "manifest.json").write_text(text, encoding="utf-8")
    print(
        f"image_count={manifest['image_count']} train_shards={manifest['train']['shard_count']} "
        f"test_shards={manifest['test']['shard_count']}",
        flush=True,
    )


def prepare(config):
    stamp_path = Path(config["work_dir"]) / "stamp.json"
    selection_path = Path(config["work_dir"]) / "selection.json"
    preview_path = Path(config["work_dir"]) / "preview.jpg"
    pvc_manifest = Path(config["shard_dir"]) / "manifest.json"
    stamp = read_stamp(stamp_path)
    if stamp_matches(stamp, config) and layout_ready(pvc_manifest, config["weights"]):
        print("prepare_stamp=hit", flush=True)
        manifest = json.loads(pvc_manifest.read_text(encoding="utf-8"))
        ensure_weights(config["weights"])
        publish_manifest(manifest, config["shard_dir"], config["manifest"])
        return manifest

    cached = load_selection(selection_path, config)
    if cached is None:
        print(f"listing {XML_PREFIX}", flush=True)
        keys = [key for key in list_keys(XML_PREFIX) if key.endswith(".xml")]
        print(f"xml_files={len(keys)}", flush=True)
        images, raw, kept, excluded, unknown = index_images(keys)
        print_counts(raw, kept, excluded, unknown)
        require_kept(kept, config["minimum_kept"])
        train_samples, test_samples = select_splits(
            images,
            len(CLASSES),
            config["train_per_class"],
            config["test_per_class"],
            config["seed"],
            CLASSES,
        )
        payload = selection_payload(config, raw, kept, excluded, unknown, train_samples, test_samples)
        write_json(selection_path, payload)
        del images, keys
        print(
            f"selected train={len(train_samples)} test={len(test_samples)} "
            f"images={len({row['stem'] for row in train_samples + test_samples})}",
            flush=True,
        )
    else:
        print(f"selection_cache=hit {selection_path}", flush=True)
        print_counts(Counter(cached["raw"]), Counter(cached["kept"]), cached["excluded"], cached["unknown"])
        train_samples = cached["train"]
        test_samples = cached["test"]

    attach_jpegs(train_samples + test_samples)
    write_preview(train_samples + test_samples, preview_path)
    train = write_split(
        train_samples, Path(config["shard_dir"]) / "train", config["images_per_shard"]
    )
    test = write_split(test_samples, Path(config["shard_dir"]) / "test", config["images_per_shard"])
    for sample in train_samples + test_samples:
        sample.pop("jpeg", None)
    manifest = build_manifest(
        config["shard_dir"], train, test, train_samples, test_samples, config
    )
    ensure_weights(config["weights"])
    publish_manifest(manifest, config["shard_dir"], config["manifest"])
    write_json(
        stamp_path,
        {
            "rules": RULES,
            "seed": config["seed"],
            "train_per_class": config["train_per_class"],
            "test_per_class": config["test_per_class"],
            "classes": list(CLASSES),
            "shard_dir": config["shard_dir"],
            "weights": config["weights"],
            "image_count": manifest["image_count"],
            "class_counts": manifest["class_counts"],
        },
    )
    print(f"prepare_stamp={stamp_path}", flush=True)
    return manifest


def config_from_args(args):
    return {
        "shard_dir": str(Path(args.shard_dir)),
        "work_dir": str(Path(args.work_dir)),
        "weights": str(Path(args.weights)),
        "manifest": args.manifest,
        "train_per_class": args.train_per_class,
        "test_per_class": args.test_per_class,
        "minimum_kept": args.minimum_kept,
        "seed": args.seed,
        "images_per_shard": args.images_per_shard,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", default="/data/shards")
    parser.add_argument("--work-dir", default="/data/rareplanes")
    parser.add_argument("--weights", default="/data/models/resnet50-imagenet.pth")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--train-per-class", type=int, default=TRAIN_CAP)
    parser.add_argument("--test-per-class", type=int, default=TEST_CAP)
    parser.add_argument("--minimum-kept", type=int, default=MINIMUM_KEPT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--images-per-shard", type=int, default=IMAGES_PER_SHARD)
    args = parser.parse_args()
    try:
        prepare(config_from_args(args))
    except DownloadError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
