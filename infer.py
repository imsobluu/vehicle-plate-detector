# Detector postprocessing adapted from imsobluu/thai-plate-detector (AGPL-3.0).
"""CPU inference for a checksum-pinned model bundle."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
NMS_IOU = 0.45


def session(variant):
    path = CONFIG["variants"][variant]
    raw = (ROOT / path).read_bytes()
    hashes = {
        k: v
        for v, k in (
            line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    if hashlib.sha256(raw).hexdigest() != hashes[path]:
        raise ValueError("Model digest mismatch")
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    for pool in ("inter", "intra"):
        opts.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
    return ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])


def overlap(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return intersection / max(1e-12, area(a) + area(b) - intersection)


def letterbox(image, size):
    """Build a float32 NCHW letterboxed tensor and ``(w, h, a, b, left, top)`` geometry."""
    w, h = image.size
    scale = size / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - a) // 2, (size - b) // 2
    frame = Image.new("RGB", (size, size), (114, 114, 114))
    frame.paste(
        image.convert("RGB").resize((a, b), Image.Resampling.BILINEAR), (left, top)
    )
    x = np.ascontiguousarray(
        np.asarray(frame).transpose(2, 0, 1)[None], dtype=np.float32
    )
    x *= np.float32(1 / 255)
    return x, (w, h, a, b, left, top)


def filter_candidates(
    output,
    width,
    height,
    size,
    *,
    threshold=0.05,
    max_detections=3,
    nms_iou=NMS_IOU,
    geometry=None,
    stable_sort=False,
):
    """Vectorized box decoding, clamping, score filtering, and greedy IoU NMS.

    By default (``stable_sort=False``), sorts the complete anchor score array
    with ``np.argsort(-scores)`` before threshold and positive-area filtering
    to match the original ``detect.py`` loop identically (including tie order).
    Pass ``stable_sort=True`` only when historical stable tie-breaking parity
    (such as published ``vrp-curves.json`` reports) is explicitly needed.
    """
    if type(max_detections) is not int or not 1 <= max_detections <= 100:
        raise ValueError("Expected a detection limit from 1 to 100")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a confidence threshold in [0, 1]")
    if not 0 <= nms_iou <= 1:
        raise ValueError("Expected an NMS IoU threshold in [0, 1]")
    expected_anchors = sum((size // s) ** 2 for s in (8, 16, 32))
    if output.shape != (1, 5, expected_anchors) or not np.isfinite(output).all():
        raise ValueError("Invalid detector output")

    if geometry is None:
        scale = size / max(width, height)
        a, b = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (size - a) // 2, (size - b) // 2
    else:
        width, height, a, b, left, top = geometry

    scores = output[0, 4]
    if stable_sort:
        active = np.flatnonzero(scores > threshold)
    else:
        full_order = np.argsort(-scores)
        active = full_order[scores[full_order] > threshold]
    if active.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0, 4), dtype=np.float64)

    sub_scores = scores[active]
    raw = output[0, :4][:, active].T
    offset = np.array([left, top, 0.0, 0.0], dtype=np.float64)
    denom = np.array([a, b, a, b], dtype=np.float64)
    boxes = (raw - offset) / denom

    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = np.maximum(0.0, cx - bw / 2.0) * width
    y1 = np.maximum(0.0, cy - bh / 2.0) * height
    x2 = np.minimum(1.0, cx + bw / 2.0) * width
    y2 = np.minimum(1.0, cy + bh / 2.0) * height

    pos = (x2 > x1) & (y2 > y1)
    if not np.any(pos):
        return np.empty((0,), dtype=np.float64), np.empty((0, 4), dtype=np.float64)

    sub_scores = sub_scores[pos]
    x1, y1, x2, y2 = x1[pos], y1[pos], x2[pos], y2[pos]
    if stable_sort:
        order = np.argsort(-sub_scores, kind="stable")
    else:
        order = np.arange(sub_scores.size, dtype=np.intp)
    areas = (x2 - x1) * (y2 - y1)

    kept = []
    while order.size > 0 and len(kept) < max_detections:
        i = int(order[0])
        kept.append(i)
        if order.size == 1 or len(kept) == max_detections:
            break
        rest = order[1:]
        iw = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        ih = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = iw * ih
        iou = inter / np.maximum(1e-12, areas[i] + areas[rest] - inter)
        order = rest[iou <= nms_iou]

    k = np.asarray(kept, dtype=np.intp)
    return (
        sub_scores[k].astype(np.float64),
        np.stack([x1[k], y1[k], x2[k], y2[k]], axis=1),
    )


def detect(runtime, image, threshold=0.05, *, max_detections=3):
    if type(max_detections) is not int or not 1 <= max_detections <= 100:
        raise ValueError("Expected a detection limit from 1 to 100")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a confidence threshold in [0, 1]")
    size = runtime.get_inputs()[0].shape[2]
    x, geometry = letterbox(image, size)
    output = runtime.run(["output0"], {"images": x})[0]
    scores, boxes = filter_candidates(
        output,
        geometry[0],
        geometry[1],
        size,
        threshold=threshold,
        max_detections=max_detections,
        geometry=geometry,
    )
    return [
        {"score": float(score), "xyxy": [float(c) for c in box]}
        for score, box in zip(scores, boxes)
    ]


def predict(runtime, image):
    kind = CONFIG["kind"]
    labels = CONFIG["labels"]
    inp = runtime.get_inputs()[0]
    h, w = inp.shape[2:]
    bilinear = Image.Resampling.BILINEAR
    if kind == "boxes":
        return detect(runtime, image, CONFIG["threshold"])
    if kind == "ctc":
        width = min(320, max(1, round(image.width * 48 / image.height)))
        crop = image.convert("RGB").resize((width, 48), bilinear)
        frame = np.zeros((48, 320, 3), dtype=np.float32)
        frame[:, :width] = np.asarray(crop, dtype=np.float32)[:, :, ::-1] / 127.5 - 1
        x = frame.transpose(2, 0, 1)[None]
    elif kind == "scene":
        im = image.convert("RGB")
        im.thumbnail((192, 192), bilinear)
        frame = Image.new("RGB", (192, 192), (114,) * 3)
        frame.paste(im, ((192 - im.width) // 2, (192 - im.height) // 2))
        x = np.asarray(frame, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    else:
        x = (
            np.asarray(image.convert("L").resize((w, h), bilinear), dtype=np.float32)[
                None, None
            ]
            / 255
        )
    outputs = runtime.run(None, {inp.name: x})
    if not all(np.isfinite(y).all() for y in outputs):
        raise ValueError("Non-finite output")
    if kind == "mask":
        return outputs[0][0, 0]
    if kind == "ctc":
        ids = outputs[0][0].argmax(-1)
        return "".join(
            labels[c] for i, c in enumerate(ids) if c and (not i or c != ids[i - 1])
        )
    if kind == "scene":
        return {
            o.name: labels[o.name][int(y[0].argmax())]
            for o, y in zip(runtime.get_outputs(), outputs)
        }
    return labels[int(outputs[0][0].argmax())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--variant", choices=CONFIG["variants"], default=next(iter(CONFIG["variants"]))
    )
    if CONFIG["kind"] == "mask":
        parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as im:
        result = predict(session(args.variant), im)
    if CONFIG["kind"] == "mask":
        with args.output.open("xb") as out:
            np.save(out, result, allow_pickle=False)
    else:
        print(json.dumps(result, ensure_ascii=False))
