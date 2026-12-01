"""pipeline.py — chain the four stages: image -> [PlateResult].

    image -> [1 detect_plates] -> Detection(corners, conf, layout)
          -> gate 1 (plate quality) -> [2 preprocess_plate] -> PlateImage
          -> [3 read_plate] -> RawText -> gate 2 (OCR quality)
          -> [4 postprocess] -> PlateResult

One PlateResult per detected plate, in detector order (best confidence first),
so a caller can draw every detection. A plate that is not worth reading, or whose
reading failed a gate, comes back with `valid=False` and the gate's `reason`
(too_small, clipped_edge, bad_aspect_ratio, blurry, bad_length, bad_format,
low_mean_conf, low_char_conf, preprocess_failed), or the grammar reason of
Stage 4. Callers keep what they need: `valid`, and `conf` / `score` thresholds
(`cfg.postprocess.min_confidence` is not applied here).

Heavy models are created once (`load_models`) and passed in.
Python 3.9 compatible.
"""
from __future__ import annotations

from typing import List

import numpy as np

from .config import Config
from .detector import detect_plates, load_detector
from .postprocess import postprocess
from .preprocess import check_plate_quality, preprocess_plate
from .recognizer import check_ocr_quality, load_recognizer, read_plate
from .schemas import Detection, Models, PlateResult

# The corners could not be rectified (degenerate / invalid quad).
REASON_PREPROCESS_FAILED = "preprocess_failed"


def load_models(cfg: Config) -> Models:
    """Load the detector and the OCR reader once (slow; weights come from `cfg`)."""
    return Models(detector=load_detector(cfg.detector), ocr=load_recognizer())


def _check_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("image must be a non-empty uint8 numpy array")
    if image.ndim not in (2, 3):
        raise ValueError(f"unsupported image shape {image.shape}")


def _rejected(det: Detection, reason: str) -> PlateResult:
    """A detection that was not read: empty text, the reason, corners kept for drawing."""
    return PlateResult(text="", valid=False, reason=reason, det_conf=det.conf,
                       score=0.0, corners=det.corners)


def recognize_plate(image: np.ndarray, det: Detection, models: Models,
                    cfg: Config) -> PlateResult:
    """Stages 2-4 for ONE detection, with both quality gates.

    Order: gate 1 on the plate region -> rectify -> OCR -> Stage 4 -> gate 2 on
    the OCR text. The first failure decides `reason`: a gate-1 reject is never
    read; a gate-2 reject keeps the best-effort text of Stage 4 but is marked
    invalid. Corner/geometry errors (ValueError) become `preprocess_failed`
    instead of stopping the whole image.
    """
    try:
        gate1 = check_plate_quality(image, det.corners, cfg.quality,
                                    cfg.preprocess, det.layout)
        if not gate1.ok:
            return _rejected(det, gate1.reason)
        plate = preprocess_plate(image, det.corners, cfg.preprocess,
                                 layout_hint=det.layout)
    except ValueError:
        return _rejected(det, REASON_PREPROCESS_FAILED)

    raw = read_plate(plate, models.ocr, cfg.recognizer)
    res = postprocess(raw, plate.layout, cfg.postprocess)
    gate2 = check_ocr_quality(raw, plate.layout, cfg.recognizer, cfg.quality)
    if not gate2.ok:
        res.valid = False
        res.reason = gate2.reason
    res.det_conf = det.conf
    res.score = det.conf * res.conf          # s = c_det * c_ocr
    res.corners = det.corners
    return res


def recognize(image: np.ndarray, models: Models, cfg: Config) -> List[PlateResult]:
    """Stage 1 -> 4 on one image (BGR or gray uint8). Raises ValueError for an
    invalid image; never for a bad plate (see `recognize_plate`)."""
    _check_image(image)
    return [recognize_plate(image, det, models, cfg)
            for det in detect_plates(image, models.detector, cfg.detector)]