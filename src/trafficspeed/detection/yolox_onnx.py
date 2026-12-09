"""YOLOX ONNX detector backend (Apache-2.0 model, ONNX Runtime MIT).

Pre- and post-processing follow the official YOLOX ONNX demo:
BGR input, top-left letterbox padded with 114, no mean/std normalization,
grid + stride decoding, score = objectness * class probability.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import VEHICLE_CLASSES, Detections

# COCO indices for the vehicle classes we keep.
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
STRIDES = (8, 16, 32)


def letterbox(image_bgr: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    import cv2

    h, w = image_bgr.shape[:2]
    ratio = min(size[0] / h, size[1] / w)
    resized = cv2.resize(image_bgr, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR)
    padded = np.full((size[0], size[1], 3), 114, dtype=np.uint8)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    chw = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)
    return chw[None], ratio


def decode(raw: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Turn raw (1, N, 5+C) grid outputs into (N, 5+C) with cx, cy, w, h in input pixels."""
    grids, strides = [], []
    for stride in STRIDES:
        gh, gw = size[0] // stride, size[1] // stride
        yv, xv = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((gh * gw, 1), stride))
    grid = np.concatenate(grids).astype(np.float32)
    stride = np.concatenate(strides).astype(np.float32)
    out = raw[0].astype(np.float32).copy()
    if out.shape[0] != grid.shape[0]:
        raise ValueError(f"expected {grid.shape[0]} anchors, got {out.shape[0]}")
    out[:, :2] = (out[:, :2] + grid) * stride
    out[:, 2:4] = np.exp(out[:, 2:4]) * stride
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression. Returns kept indices sorted by score."""
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def postprocess(
    decoded: np.ndarray,
    ratio: float,
    score_threshold: float,
    iou_threshold: float,
) -> Detections:
    obj = decoded[:, 4:5]
    cls = decoded[:, 5:]
    vehicle_idx = np.array(sorted(COCO_VEHICLES))
    scores_all = obj * cls[:, vehicle_idx]
    best = scores_all.argmax(1)
    scores = scores_all[np.arange(len(best)), best]
    mask = scores >= score_threshold
    if not mask.any():
        return Detections.empty()
    cx, cy, w, h = decoded[mask, :4].T
    boxes = np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1) / ratio
    scores, labels = scores[mask], vehicle_idx[best[mask]]
    # Class-aware NMS via per-class coordinate offsets.
    offset = labels[:, None].astype(np.float32) * (boxes.max() + 1.0)
    keep = nms(boxes + offset, scores, iou_threshold)
    names = tuple(COCO_VEHICLES[int(c)] for c in labels[keep])
    assert all(n in VEHICLE_CLASSES for n in names)
    return Detections(boxes[keep].astype(np.float32), scores[keep].astype(np.float32), names)


def resolve_input_size(model_shape, requested: tuple[int, int] | None) -> tuple[int, int]:
    """Pick the (height, width) fed to the model.

    A model exported with a fixed input (the official yolox_s.onnx is 640x640)
    only accepts that size. A model with dynamic height/width accepts any
    multiple of the largest stride (32); larger sizes help with distant vehicles
    at the cost of speed.
    """
    dims = list(model_shape)[-2:] if model_shape is not None else [None, None]
    fixed = tuple(d if isinstance(d, int) and d > 0 else None for d in dims)
    if requested is None:
        if None in fixed:
            return (640, 640)
        return fixed  # type: ignore[return-value]
    h, w = requested
    if h <= 0 or w <= 0 or h % STRIDES[-1] or w % STRIDES[-1]:
        raise ValueError(f"input size must be positive multiples of {STRIDES[-1]}, got {h}x{w}")
    for got, want, name in ((h, fixed[0], "height"), (w, fixed[1], "width")):
        if want is not None and got != want:
            raise ValueError(
                f"this model has a fixed input {name} of {want}; export a model with dynamic or larger "
                "input, or use --crop-to-gates to keep more pixels of distant vehicles"
            )
    return (h, w)


class YoloxOnnxDetector:
    def __init__(
        self,
        model_path: str | Path,
        input_size: tuple[int, int] | None = None,
        score_threshold: float = 0.3,
        iou_threshold: float = 0.45,
        threads: int | None = None,
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
    ) -> None:
        """providers: ONNX Runtime execution providers in priority order, e.g.
        ("CoreMLExecutionProvider", "CPUExecutionProvider") on Apple silicon."""
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), options, providers=list(providers))
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.input_size = resolve_input_size(model_input.shape, input_size)
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold

    def detect(self, image_bgr: np.ndarray) -> Detections:
        blob, ratio = letterbox(image_bgr, self.input_size)
        raw = self.session.run(None, {self.input_name: blob})[0]
        dets = postprocess(decode(raw, self.input_size), ratio, self.score_threshold, self.iou_threshold)
        if len(dets):
            h, w = image_bgr.shape[:2]
            xyxy = dets.xyxy.copy()
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
            dets = Detections(xyxy, dets.confidence, dets.class_name)
        return dets
