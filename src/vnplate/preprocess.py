"""preprocess.py — Stage 2: rectify the detected plate and normalise its look.

Input : the full image and the 4 corners found by Stage 1 (any order).
Output: PlateImage(rect, gray, layout) for Stage 3.

Why this stage exists for Vietnamese plates (PROJECT_CONTEXT section 7.2):
  D2  one-row (~4.3:1) and two-row (~1.4:1) plates need different canvases, so
      the layout is decided *before* the warp.
  D3  white-on-blue/red plates are inverted so the text is always dark on light
      (judged on the plate core, ignoring the frame).
Edge-preserving filters are used so the thin '.' and '-' survive.

Python 3.9 compatible.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .config import PreprocessConfig, QualityConfig
from .schemas import (LAYOUT_ONE_ROW, LAYOUT_TWO_ROW, REASON_BAD_ASPECT,
                      REASON_BLURRY, REASON_CLIPPED_EDGE, REASON_TOO_SMALL,
                      PlateImage, QualityResult)
from .utils.geometry import order_corners, quad_size


# ---------------------------------------------------------------- validation
def _as_bgr(image: np.ndarray) -> np.ndarray:
    """Return a 3-channel uint8 view/copy of `image`, or raise ValueError.

    Accepts gray (H, W), BGR (H, W, 3) and BGRA (H, W, 4). The input is never
    modified.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty numpy array")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"unsupported image shape {image.shape}")


def _check_gray(gray: np.ndarray) -> None:
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2
            or gray.size == 0 or gray.dtype != np.uint8):
        raise ValueError("gray must be a non-empty 2-D uint8 array")


# ---------------------------------------------------------------- layout (D2)
def classify_layout(pts: np.ndarray, tau: float) -> str:
    """Pick the layout from the aspect ratio of an ORDERED quad (rule 8).

    `W / H >= tau` -> one_row, else two_row. A quad with zero (or NaN) width or
    height cannot be rectified, so it raises ValueError instead of dividing by 0.
    """
    width, height = quad_size(pts)
    if not (width > 0.0 and height > 0.0):
        raise ValueError(f"degenerate quad: width={width}, height={height}")
    return LAYOUT_ONE_ROW if width / height >= tau else LAYOUT_TWO_ROW


def resolve_layout(pts: np.ndarray, tau: float,
                   hint: Optional[str] = None) -> str:
    """Layout of the plate: the Stage 1 class hint wins, the ratio rule is the
    fallback (and still validates the quad, so a degenerate quad always raises).

    The detector sees the whole plate (digit rows, frame, colour) and is not
    fooled by the perspective shear that distorts W/H, which is why it is
    preferred over the aspect-ratio rule when it is available.
    """
    by_ratio = classify_layout(pts, tau)
    if hint is None:
        return by_ratio
    if hint not in (LAYOUT_ONE_ROW, LAYOUT_TWO_ROW):
        raise ValueError(f"unknown layout hint: {hint!r}")
    return hint


# ---------------------------------------------------------------- geometry
def warp_plate(image: np.ndarray, pts: np.ndarray,
               size: Tuple[int, int]) -> np.ndarray:
    """Perspective-warp the ordered quad `pts` onto a (W, H) canvas.

    Kept separate from preprocess_plate so the geometric step (ablation A1) can
    be tested and measured on its own.
    """
    width, height = size
    dst = np.array([[0, 0], [width - 1, 0],
                    [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.asarray(pts, dtype=np.float32), dst)
    return cv2.warpPerspective(image, matrix, (width, height),
                               flags=cv2.INTER_CUBIC)


# ---------------------------------------------------------------- photometry
def ensure_dark_on_light(gray: np.ndarray, margin: float = 0.15) -> np.ndarray:
    """Return `gray` with dark text on a light background (D3, polarity rule).

    Otsu splits the plate into two classes; rho is the share of the bright
    class. The text is the minority, so rho < 0.5 means bright text -> invert.
    Both the threshold and rho are measured on the central core (`margin` of
    each side is ignored) so a thick black border or a shadow at the edge does
    not flip the decision. A constant core has no text; the image is returned
    unchanged. The input is not modified (an inversion returns a new array).
    """
    _check_gray(gray)
    if not 0.0 <= margin < 0.5:
        raise ValueError("margin must be in [0, 0.5)")
    h, w = gray.shape
    dy, dx = int(margin * h), int(margin * w)
    core = gray[dy:h - dy, dx:w - dx]
    if core.size == 0:
        core = gray
    if core.min() == core.max():
        return gray
    threshold, _ = cv2.threshold(core, 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rho = float(np.count_nonzero(core > threshold)) / core.size
    return cv2.bitwise_not(gray) if rho < 0.5 else gray


def unsharp_mask(gray: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Sharpen with I + amount * (I - G_sigma * I), saturated to uint8."""
    _check_gray(gray)
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    # addWeighted(I, 1 + a, blur, -a) == I + a * (I - blur), with uint8 clipping
    return cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0.0)


def enhance_gray(rect: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Photometric chain on a rectified BGR plate -> uint8 gray, dark on light.

    Order follows section 7.2: gray -> bilateral -> CLAHE -> polarity -> unsharp.
    Polarity comes after CLAHE (as specified) and before sharpening.
    """
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, cfg.bilateral_d,
                               cfg.bilateral_sigma_color,
                               cfg.bilateral_sigma_space)
    tile = tuple(int(v) for v in cfg.clahe_tile_grid)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=tile)
    gray = clahe.apply(gray)
    gray = ensure_dark_on_light(gray, cfg.polarity_margin)
    return unsharp_mask(gray, cfg.unsharp_sigma, cfg.unsharp_amount)


# ---------------------------------------------------------------- quality gate 1
def plate_blur_score(image: np.ndarray, pts: np.ndarray) -> float:
    """Laplacian variance of the plate at NATIVE resolution (higher = sharper).

    The ordered quad is warped to its own size (no upscaling), so the score does
    not depend on the canvas size and is not flattered by interpolation.
    """
    width, height = quad_size(pts)
    size = (max(2, int(round(width))), max(2, int(round(height))))
    gray = cv2.cvtColor(warp_plate(_as_bgr(image), pts, size), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _touches_border(pts: np.ndarray, img_w: int, img_h: int, margin: float) -> bool:
    """True when any corner lies within `margin` px of the image border (or outside)."""
    return bool(np.any(pts[:, 0] < margin) or np.any(pts[:, 1] < margin)
                or np.any(pts[:, 0] > img_w - 1 - margin)
                or np.any(pts[:, 1] > img_h - 1 - margin))


def check_plate_quality(image: np.ndarray, corners: np.ndarray,
                        cfg: QualityConfig, pre_cfg: PreprocessConfig,
                        layout_hint: Optional[str] = None) -> QualityResult:
    """Gate 1: is this detected plate worth reading?  (run before Stage 2/3)

    Checks, in this order, and reports the FIRST one that fails:
      too_small        quad narrower/shorter than the limits of its layout
      clipped_edge     a corner within `edge_margin_px` of the image border
      bad_aspect_ratio w/h outside the range of its layout (partly hidden / too oblique)
      blurry           Laplacian variance (native resolution) < `min_blur_score`
    The layout is the detector's hint (BSD/BSV) or, without it, the aspect-ratio
    rule. `metrics` always holds width, height, aspect, border_distance and
    blur_score so thresholds can be calibrated from the numbers. Raises
    ValueError for an invalid image or corners, like preprocess_plate.
    """
    bgr = _as_bgr(image)
    pts = order_corners(corners)
    if not cfg.enabled:
        return QualityResult(True)
    width, height = quad_size(pts)
    if not (width > 0.0 and height > 0.0):
        return QualityResult(False, REASON_TOO_SMALL, {"width": float(width), "height": float(height)})

    layout = resolve_layout(pts, pre_cfg.layout_ratio_threshold, layout_hint)
    lim = cfg.limits[layout]
    img_h, img_w = bgr.shape[:2]
    border = float(min(pts[:, 0].min(), pts[:, 1].min(),
                       img_w - 1 - pts[:, 0].max(), img_h - 1 - pts[:, 1].max()))
    aspect = width / height
    blur = plate_blur_score(bgr, pts)
    metrics = {"width": float(width), "height": float(height), "aspect": float(aspect),
               "border_distance": border, "blur_score": blur}

    if width < lim.min_width or height < lim.min_height:
        return QualityResult(False, REASON_TOO_SMALL, metrics)
    if _touches_border(pts, img_w, img_h, cfg.edge_margin_px):
        return QualityResult(False, REASON_CLIPPED_EDGE, metrics)
    if not lim.min_aspect <= aspect <= lim.max_aspect:
        return QualityResult(False, REASON_BAD_ASPECT, metrics)
    if blur < cfg.min_blur_score:
        return QualityResult(False, REASON_BLURRY, metrics)
    return QualityResult(True, "", metrics)


# ---------------------------------------------------------------- public API
def preprocess_plate(image: np.ndarray, corners: np.ndarray,
                     cfg: PreprocessConfig,
                     layout_hint: Optional[str] = None) -> PlateImage:
    """Stage 2 entry point: image + 4 corners -> PlateImage.

    `layout_hint` is `Detection.layout` (from the BSD/BSV class); when None the
    layout comes from the aspect-ratio rule. Raises ValueError for an invalid
    image, invalid corners (see order_corners), a degenerate quad or an unknown
    hint. `cfg` is `Config.preprocess`.
    """
    bgr = _as_bgr(image)
    pts = order_corners(corners)                      # TL, TR, BR, BL
    layout = resolve_layout(pts, cfg.layout_ratio_threshold, layout_hint)
    rect = warp_plate(bgr, pts, cfg.canvas[layout])
    gray = enhance_gray(rect, cfg)
    return PlateImage(rect=rect, gray=gray, layout=layout)