"""recognizer.py — Stage 3: read the text of a rectified plate with EasyOCR.

Why this stage exists (D2, D4): a generic OCR reads one line, so on a two-row
plate it would merge or misorder the rows. We split the rows ourselves, read
the top row then the bottom row, and keep only characters of the plate
alphabet. Grammar and character correction belong to Stage 4 (postprocess).

EasyOCR replaces PaddleOCR (unsupported on the development machine); the rest
of the Stage 3 design is unchanged (PROJECT_CONTEXT.md §7.3).

Accuracy measures added after the first measurements on real crops:
  * engine "readtext": EasyOCR's own detector crops tightly around the text,
    which beat recognition-only on loose rows (CER 0.43 vs much worse).
  * variants: the plate is read several ways (plain, deskewed, deskewed with the
    frame strokes removed). The reading whose row lengths fit the plate grammar
    wins; ties go to the higher confidence, then to the earlier variant.
  * sharpness gate: a plate too blurry to read is skipped instead of guessed.
Layout (one_row / two_row) is decided upstream (BSD/BSV class, Stage 2) and is
taken as given here.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

import cv2
import numpy as np

from .config import RecognizerConfig
from .schemas import LAYOUT_ONE_ROW, LAYOUT_TWO_ROW, PlateImage, RawText

# Row split searches for the emptiest horizontal line between these fractions
# of the plate height (§8: y* = argmin_{0.4H <= y <= 0.6H} P(y)).
_SPLIT_BAND = (0.4, 0.6)
_WHITE = 255

# variant name -> (deskew the plate, remove frame strokes from each row)
_VARIANT_FLAGS = {
    "plain": (False, False),
    "deskew": (True, False),
    "clean": (False, True),
    "deskew_clean": (True, True),
}
VARIANTS = tuple(_VARIANT_FLAGS)
ENGINES = ("readtext", "recognize")

# Frame-stroke removal geometry (fractions of the row size).
_FRAME_EDGE_PX = 2          # a component "touches" the edge within this many px
_FRAME_SIDE_MAX_W = 0.08    # side strokes are thinner than this share of the width
_FRAME_SIDE_MIN_H = 0.6     # ... and taller than this share of the height
_FRAME_LONG_MIN_W = 0.5     # top/bottom strokes span at least this share of the width
_DESKEW_PAD = 0.2           # white margin added left/right before shearing


# ---------------------------------------------------------------- loading
def load_recognizer(languages: Sequence[str] = ("en",), gpu: bool = False) -> Any:
    """Create the EasyOCR reader stored in ``Models.ocr`` (once per run).

    ``gpu=False``: the Intel development machine has no CUDA/MPS path for
    EasyOCR. The first call downloads the model weights (needs network).
    easyocr is imported lazily so the rest of the package works without it.
    """
    try:
        import easyocr
    except ImportError as exc:  # pragma: no cover - message only
        raise ImportError(
            "easyocr is required for Stage 3 (pip install easyocr==1.7.2)"
        ) from exc
    return easyocr.Reader(list(languages), gpu=gpu, verbose=False)


# ---------------------------------------------------------------- image helpers
def find_row_split(gray: np.ndarray) -> int:
    """Return the y coordinate where a two-row plate is cut (§8 row split).

    Binarise with Otsu (text = 1), take the horizontal projection P(y) and
    pick the emptiest line inside the 0.4H-0.6H band. If the band carries no
    information (blank image, constant profile, tiny image) fall back to H//2.
    """
    h = gray.shape[0]
    fallback = h // 2
    lo = int(_SPLIT_BAND[0] * h)
    hi = int(_SPLIT_BAND[1] * h)
    if hi <= lo:
        return fallback
    # Stage 2 guarantees dark text on light background -> inverse threshold.
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    profile = (binary > 0).sum(axis=1)
    band = profile[lo:hi]
    if band.min() == band.max():
        return fallback
    return lo + int(np.argmin(band))


def split_rows(gray: np.ndarray, layout: str) -> List[np.ndarray]:
    """one_row -> [whole plate]; two_row -> [top, bottom] cut at the gap."""
    if layout == LAYOUT_ONE_ROW:
        return [gray]
    if layout != LAYOUT_TWO_ROW:
        raise ValueError(f"unknown layout: {layout!r}")
    if gray.shape[0] < 2:
        raise ValueError("plate too short to split into two rows")
    y = find_row_split(gray)
    y = min(max(y, 1), gray.shape[0] - 1)      # both rows must be non-empty
    return [gray[:y, :], gray[y:, :]]


def resize_keep_ratio(img: np.ndarray, height: int) -> np.ndarray:
    """Scale to a fixed height, keeping the aspect ratio."""
    h, w = img.shape[:2]
    if h < 1 or w < 1 or height < 1:
        raise ValueError("cannot resize an empty image")
    scale = height / h
    new_w = max(1, int(round(w * scale)))
    return cv2.resize(img, (new_w, height), interpolation=cv2.INTER_CUBIC)


def pad_border(img: np.ndarray, p: int, value: int = _WHITE) -> np.ndarray:
    """Add a constant border so edge characters are not clipped (D4)."""
    return cv2.copyMakeBorder(
        img, p, p, p, p, cv2.BORDER_CONSTANT, value=value)


def keep_only(s: str, alphabet: str) -> str:
    """Drop every character that is not in the plate alphabet (D4)."""
    return "".join(c for c in s if c in alphabet)


# ---------------------------------------------------------------- OCR glue
def merge_fragments(results: Sequence[Any]) -> Tuple[str, float]:
    """Turn EasyOCR output ``[(bbox, text, conf), ...]`` into ``(text, conf)``.

    Fragments are ordered left to right by their bbox, concatenated without
    separator, and the confidence is the mean over fragments (§7.3).
    An empty list gives ``("", 0.0)`` (§11).
    """
    fragments = []
    for bbox, text, conf in results:
        left = min(float(pt[0]) for pt in bbox)
        fragments.append((left, str(text), float(conf)))
    if not fragments:
        return "", 0.0
    fragments.sort(key=lambda f: f[0])         # stable: keeps ties in order
    text = "".join(f[1] for f in fragments)
    conf = sum(f[2] for f in fragments) / len(fragments)
    if not math.isfinite(conf):
        conf = 0.0
    return text, min(max(conf, 0.0), 1.0)


def recognize_row(row_gray: np.ndarray, ocr: Any,
                  cfg: RecognizerConfig) -> Tuple[str, float]:
    """Read one physical row: resize, pad, OCR, filter (engine "recognize").

    Uses ``Reader.recognize`` (recognition only, D4; takes a 2-D gray image): the row is already one
    known text line, so EasyOCR's CRAFT detector is skipped. ``allowlist``
    restricts decoding to the plate alphabet from the config.
    """
    row = resize_keep_ratio(row_gray, cfg.row_height)
    row = pad_border(row, cfg.border_pad, _WHITE)
    results = ocr.recognize(row, allowlist=cfg.alphabet, detail=1)   # 2-D gray
    text, conf = merge_fragments(results)
    return keep_only(text.upper(), cfg.alphabet), conf


def readtext_row(row_gray: np.ndarray, ocr: Any,
                 cfg: RecognizerConfig) -> Tuple[str, float]:
    """Read one row with EasyOCR's detector + recognizer (engine "readtext").

    The row is passed as is (2-D gray): the detector finds the text box itself,
    which also drops most of the empty margin and frame around the characters.
    """
    results = ocr.readtext(row_gray, allowlist=cfg.alphabet, detail=1)
    text, conf = merge_fragments(results)
    return keep_only(text.upper(), cfg.alphabet), conf


# ---------------------------------------------------------------- variants
def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper). Accepts gray or BGR."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def remove_frame(row: np.ndarray) -> np.ndarray:
    """Whiten plate-frame strokes so they are not read as characters.

    Frame lines show up as extra leading/trailing '1' (e.g. '121901' for
    '219.01'). Removed: thin, tall ink components touching the left/right edge,
    and wide ones touching the top/bottom edge. Input is not modified.
    """
    h, w = row.shape
    _, ink = cv2.threshold(row, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    out = row.copy()
    m = _FRAME_EDGE_PX
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        side = ((x <= m or x + cw >= w - m)
                and cw < _FRAME_SIDE_MAX_W * w and ch >= _FRAME_SIDE_MIN_H * h)
        long_ = (y <= m or y + ch >= h - m) and cw >= _FRAME_LONG_MIN_W * w
        if side or long_:
            out[labels == i] = _WHITE
    return out


def shear_image(img: np.ndarray, s: float, fill: int) -> np.ndarray:
    """x' = x + s * (y - h/2), on an image padded left/right by 20% of its width.

    s > 0 straightens text that leans right (top further right than bottom).
    The padding keeps sheared characters inside the canvas.
    """
    h, w = img.shape
    pad = int(_DESKEW_PAD * w)
    m = np.float32([[1, s, pad - s * h / 2.0], [0, 1, 0]])
    return cv2.warpAffine(img, m, (w + 2 * pad, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def estimate_shear(gray: np.ndarray, max_shear: float, step: float) -> float:
    """Shear that makes the strokes most vertical (sharpest column-ink profile).

    Scored on the inner 80% of the plate so the frame does not dominate; one
    estimate for the whole plate (both rows lean the same way); ties prefer 0.
    """
    h, w = gray.shape
    if h < 10 or w < 10 or max_shear <= 0:
        return 0.0
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = ink[int(0.1 * h):int(0.9 * h), int(0.1 * w):int(0.9 * w)]
    n_steps = int(round(max_shear / step))
    candidates = sorted((k * step for k in range(-n_steps, n_steps + 1)), key=abs)
    best_s, best_v = 0.0, -1.0
    for s in candidates:
        profile = (shear_image(ink, s, 0) > 0).sum(axis=0)
        v = float(np.var(profile))
        if v > best_v + 1e-9:
            best_s, best_v = s, v
    return best_s


def deskew(gray: np.ndarray, cfg: RecognizerConfig) -> np.ndarray:
    """Straighten a slanted plate (perspective shear), white fill."""
    s = estimate_shear(gray, cfg.deskew_max_shear, cfg.deskew_step)
    return gray if s == 0.0 else shear_image(gray, s, _WHITE)


# ---------------------------------------------------------------- length check
def strip_separators(s: str) -> str:
    """Remove '-' and '.', which Stage 4 re-inserts."""
    return re.sub(r"[-.]", "", s)


def length_penalty(rows: Sequence[str], layout: str,
                   cfg: RecognizerConfig) -> int:
    """How many characters the rows are away from a plausible plate (0 = fits).

    two_row: row 1 within `head_len`, row 2 within `number_len`.
    one_row: the single row within head_len + number_len. A wrong row count
    counts as a violation. Ranges come from the config (never hard-coded).
    """
    if layout == LAYOUT_TWO_ROW:
        ranges = [cfg.head_len, cfg.number_len]
    else:
        ranges = [(cfg.head_len[0] + cfg.number_len[0],
                   cfg.head_len[1] + cfg.number_len[1])]
    if len(rows) != len(ranges):
        return sum(hi for _, hi in ranges)
    penalty = 0
    for row, (lo, hi) in zip(rows, ranges):
        n = len(strip_separators(row))
        penalty += max(lo - n, 0) + max(n - hi, 0)
    return penalty


# ---------------------------------------------------------------- candidates
@dataclass
class Candidate:
    """One complete reading of the plate with one preprocessing variant."""
    variant: str
    rows: List[str]
    confs: List[float]
    penalty: int                 # length_penalty; 0 = plausible plate

    @property
    def mean_conf(self) -> float:
        return sum(self.confs) / len(self.confs) if self.confs else 0.0


def select_candidate(candidates: Sequence[Candidate]) -> Candidate:
    """Fewest length violations, then highest mean confidence, then earliest."""
    if not candidates:
        raise ValueError("no candidates to choose from")
    return min(candidates, key=lambda c: (c.penalty, -c.mean_conf))


def _read_rows(row: np.ndarray, ocr: Any, cfg: RecognizerConfig) -> Tuple[str, float]:
    if cfg.engine == "readtext":
        return readtext_row(row, ocr, cfg)
    return recognize_row(row, ocr, cfg)


def read_variant(gray: np.ndarray, layout: str, variant: str, ocr: Any,
                 cfg: RecognizerConfig) -> Candidate:
    """Read the plate with one preprocessing variant."""
    if variant not in _VARIANT_FLAGS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    do_deskew, do_clean = _VARIANT_FLAGS[variant]
    img = deskew(gray, cfg) if do_deskew else gray
    texts: List[str] = []
    confs: List[float] = []
    for row in split_rows(img, layout):
        if do_clean:
            row = remove_frame(row)
        text, conf = _read_rows(row, ocr, cfg)
        texts.append(text)
        confs.append(conf)
    return Candidate(variant, texts, confs, length_penalty(texts, layout, cfg))


def _check_inputs(plate: PlateImage, ocr: Any, cfg: RecognizerConfig) -> None:
    gray = plate.gray
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2
            or gray.size == 0 or gray.dtype != np.uint8):
        raise ValueError("plate.gray must be a non-empty 2-D uint8 array")
    if ocr is None:
        raise ValueError("ocr reader is required")
    if cfg.engine not in ENGINES:
        raise ValueError(f"unknown engine {cfg.engine!r}; choose from {ENGINES}")
    if not cfg.variants:
        raise ValueError("cfg.variants must not be empty")


# ---------------------------------------------------------------- public API
def read_candidates(plate: PlateImage, ocr: Any,
                    cfg: RecognizerConfig) -> List[Candidate]:
    """Every configured variant's reading (used by read_plate and by the eval)."""
    _check_inputs(plate, ocr, cfg)
    return [read_variant(plate.gray, plate.layout, v, ocr, cfg)
            for v in cfg.variants]


def read_plate(plate: PlateImage, ocr: Any, cfg: RecognizerConfig) -> RawText:
    """Stage 3: ``PlateImage`` -> ``RawText`` (one entry per row, top first).

    A plate whose rectified image is sharper than `cfg.min_sharpness` is read
    with every variant and the best candidate is returned; a blurrier plate
    yields empty rows (confidence 0), which Stage 4 reports as invalid.
    """
    _check_inputs(plate, ocr, cfg)
    n_rows = 2 if plate.layout == LAYOUT_TWO_ROW else 1
    if cfg.min_sharpness > 0 and sharpness(plate.rect) < cfg.min_sharpness:
        return RawText(rows=[""] * n_rows, row_conf=[0.0] * n_rows)
    best = select_candidate(read_candidates(plate, ocr, cfg))
    return RawText(rows=best.rows, row_conf=best.confs)