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
    frame strokes removed). Each reading gets score = penalty_weight * length
    violations - mean confidence - structure bonus; the lowest score wins.
  * rows are resized to row_height and padded before readtext, junk boxes
    (dirt, frame pieces) are dropped before merging, separators are never
    requested from the OCR (Stage 4 re-inserts them) and the number row of a
    two-row plate is digits only.
  * sharpness gate: a plate too blurry to read is skipped instead of guessed.
  * second round (error analysis: "1 -> lost" vs "(extra) -> 1", merged/split
    boxes, empty head rows): the embossed outer border is cut by POSITION
    (`side_crop_frac`) instead of filtering thin glyphs, thin fragments are
    dropped only when centred at the outer edge, readtext is run with more
    sensitive thresholds and narrow `width_ths` so each character is its own
    box, tiny boxes are dropped by area, `remove_frame` may not wipe more than a
    fraction of a row's ink, and an empty head row is retried once with
    `readtext_retry_params`.
Layout (one_row / two_row) is decided upstream (BSD/BSV class, Stage 2) and is
taken as given here.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import QualityConfig, RecognizerConfig
from .schemas import (LAYOUT_ONE_ROW, LAYOUT_TWO_ROW, REASON_BAD_FORMAT,
                      REASON_BAD_LENGTH, REASON_LOW_CHAR_CONF,
                      REASON_LOW_MEAN_CONF, PlateImage, QualityResult, RawText)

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


def crop_side_margins(gray: np.ndarray, frac: float) -> np.ndarray:
    """Cut `frac` of the width off the left and right of a rectified plate.

    The embossed outer border sits there and is read as an extra '1'. Cutting
    by POSITION (not by glyph shape) keeps a genuine thin '1' inside the plate.
    `frac == 0` returns the input; a crop that would leave < 2 columns is
    skipped. The input is not modified (a view is returned).
    """
    if not 0.0 <= frac < 0.5:
        raise ValueError("frac must be in [0, 0.5)")
    w = gray.shape[1]
    dx = int(round(frac * w))
    if dx == 0 or w - 2 * dx < 2:
        return gray
    return gray[:, dx:w - dx]


# ---------------------------------------------------------------- OCR glue
@dataclass(frozen=True)
class FragmentFilter:
    """Geometry used to drop junk fragments before merging (image coordinates).

    A fragment is dropped when
      * its box is shorter than `min_height_ratio * ref_height` (dots, screws), or
      * its box area is below `min_area_ratio * ref_area` (scratches, dirt), or
      * it is thinner than `edge_min_aspect` (w/h) AND its centre x lies in the
        outer `edge_center_frac` of the image width: a leftover piece of the
        plate frame. Thin boxes anywhere else are kept (a real '1' is thin).
    Without `edge_center_frac` the older rule applies: a box whose edge is within
    `edge_frac` of the content (`left`..`right`) counts as hugging the edge.
    """
    ref_height: float            # row height after resizing (cfg.row_height)
    left: float                  # x where the content starts (= padding)
    right: float                 # x where the content ends
    min_height_ratio: float
    edge_min_aspect: float
    edge_frac: float = 0.03      # legacy "hugging" share of the content width
    min_area_ratio: float = 0.0  # 0 disables the area test
    ref_area: float = 0.0        # area of the prepared row (width * height)
    edge_center_frac: Optional[float] = None   # centre-based edge rule when set
    image_width: float = 0.0     # width of the prepared row (needed with edge_center_frac)

    def _near_edge(self, xs: Sequence[float]) -> bool:
        if self.edge_center_frac is not None and self.image_width > 0:
            cx = (min(xs) + max(xs)) / 2.0
            frac = self.edge_center_frac
            return cx < frac * self.image_width or cx > (1.0 - frac) * self.image_width
        edge = self.edge_frac * max(self.right - self.left, 0.0)
        return min(xs) <= self.left + edge or max(xs) >= self.right - edge

    def keeps(self, bbox: Sequence[Sequence[float]]) -> bool:
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if h <= 0 or h < self.min_height_ratio * self.ref_height:
            return False
        if self.min_area_ratio > 0 and w * h < self.min_area_ratio * self.ref_area:
            return False
        return not (self._near_edge(xs) and w / h < self.edge_min_aspect)


def merge_fragments(results: Sequence[Any],
                    geometry: Optional[FragmentFilter] = None) -> Tuple[str, float]:
    """Turn EasyOCR output ``[(bbox, text, conf), ...]`` into ``(text, conf)``.

    Junk fragments are removed first when `geometry` is given. The rest are
    ordered left to right by their bbox, concatenated without separator, and
    the confidence is the mean over the kept fragments (§7.3).
    An empty (or fully filtered) list gives ``("", 0.0)`` (§11).
    """
    fragments = []
    for bbox, text, conf in results:
        if geometry is not None and not geometry.keeps(bbox):
            continue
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


def row_allowlist(layout: str, row_index: int, cfg: RecognizerConfig) -> str:
    """Characters EasyOCR may output for one row (separators never included).

    The number row of a two-row plate is 100% digits, so letters are excluded
    there; every other row may use the whole plate alphabet.
    """
    base = cfg.engine_allowlist
    if layout == LAYOUT_TWO_ROW and row_index == 1:
        return "".join(c for c in base if c.isdigit())
    return base


def prepare_row(row_gray: np.ndarray, cfg: RecognizerConfig) -> np.ndarray:
    """Resize to `cfg.row_height` and add white padding, so characters at the
    cut edges of `split_rows` are not clipped by the detector."""
    row = resize_keep_ratio(row_gray, cfg.row_height)
    return pad_border(row, cfg.border_pad, _WHITE)


def recognize_row(row_gray: np.ndarray, ocr: Any, cfg: RecognizerConfig,
                  allowlist: Optional[str] = None) -> Tuple[str, float]:
    """Read one physical row: resize, pad, OCR, filter (engine "recognize").

    Uses ``Reader.recognize`` (recognition only, D4; takes a 2-D gray image):
    the row is one known text line, so EasyOCR's CRAFT detector is skipped.
    """
    allow = cfg.engine_allowlist if allowlist is None else allowlist
    row = prepare_row(row_gray, cfg)
    results = ocr.recognize(row, allowlist=allow, detail=1)
    text, conf = merge_fragments(results)
    return keep_only(text.upper(), allow), conf


def readtext_row(row_gray: np.ndarray, ocr: Any, cfg: RecognizerConfig,
                 allowlist: Optional[str] = None,
                 extra_params: Optional[Dict[str, float]] = None) -> Tuple[str, float]:
    """Read one row with EasyOCR's detector + recognizer (engine "readtext").

    The row is resized and padded first (`prepare_row`). `readtext` is tuned
    with `cfg.readtext_params` (`extra_params` override them, used by the empty
    head-row retry), and boxes that are clearly not characters (see
    `FragmentFilter`) are dropped before the text is merged.
    """
    allow = cfg.engine_allowlist if allowlist is None else allowlist
    row = prepare_row(row_gray, cfg)
    height, width = row.shape[:2]
    geometry = FragmentFilter(
        ref_height=float(cfg.row_height),
        left=float(cfg.border_pad), right=float(width - cfg.border_pad),
        min_height_ratio=cfg.frag_min_height_ratio,
        edge_min_aspect=cfg.frag_edge_min_aspect,
        min_area_ratio=cfg.frag_min_area_ratio,
        ref_area=float(height * width),
        edge_center_frac=cfg.frag_edge_center_frac,
        image_width=float(width))
    params = dict(cfg.readtext_params)
    if extra_params:
        params.update(extra_params)
    results = ocr.readtext(row, allowlist=allow, detail=1, **params)
    text, conf = merge_fragments(results, geometry)
    return keep_only(text.upper(), allow), conf


# ---------------------------------------------------------------- variants
def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper). Accepts gray or BGR."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def remove_frame(row: np.ndarray,
                 max_removed_frac: Optional[float] = None) -> np.ndarray:
    """Whiten plate-frame strokes so they are not read as characters.

    Frame lines show up as extra leading/trailing '1' (e.g. '121901' for
    '219.01'). Removed: thin, tall ink components touching the left/right edge,
    and wide ones touching the top/bottom edge. With `max_removed_frac` the
    removal stops before more than that share of the row's ink is erased
    (smallest components first), so a row is never wiped to empty. Input is
    not modified.
    """
    h, w = row.shape
    _, ink = cv2.threshold(row, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    out = row.copy()
    m = _FRAME_EDGE_PX
    doomed = []                                   # (area, label)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        side = ((x <= m or x + cw >= w - m)
                and cw < _FRAME_SIDE_MAX_W * w and ch >= _FRAME_SIDE_MIN_H * h)
        long_ = (y <= m or y + ch >= h - m) and cw >= _FRAME_LONG_MIN_W * w
        if side or long_:
            doomed.append((int(area), i))
    budget = None
    if max_removed_frac is not None:
        budget = max_removed_frac * float(np.count_nonzero(ink))
    removed = 0
    for area, i in sorted(doomed):
        if budget is not None and removed + area > budget:
            break
        out[labels == i] = _WHITE
        removed += area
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
def series_letters(cfg: RecognizerConfig) -> str:
    """Series letters = the letters of the OCR alphabet (same set as Stage 4)."""
    return "".join(c for c in cfg.alphabet if c.isalpha())


def structure_ok(rows: Sequence[str], layout: str, cfg: RecognizerConfig) -> bool:
    """Do the rows have the shape of a Vietnamese plate?

    two_row: row 1 starts with 2 digits + a series letter, row 2 is all digits.
    one_row: the single row starts with 2 digits + a series letter and the rest
    is letters/digits. Says nothing about length (see `length_penalty`).
    """
    letters = series_letters(cfg)
    if not letters:
        return False
    clean = [strip_separators(r) for r in rows]
    head = r"\d{2}[" + re.escape(letters) + "]"
    if layout == LAYOUT_TWO_ROW:
        return (len(clean) == 2 and re.match("^" + head, clean[0]) is not None
                and re.fullmatch(r"\d+", clean[1]) is not None)
    return (len(clean) == 1 and re.fullmatch(
        head + "[" + re.escape(letters) + "0-9]*", clean[0]) is not None)


@dataclass
class Candidate:
    """One complete reading of the plate with one preprocessing variant."""
    variant: str
    rows: List[str]
    confs: List[float]
    penalty: int                 # length_penalty; 0 = plausible plate
    structure: bool = False      # structure_ok: rows look like a plate

    @property
    def mean_conf(self) -> float:
        return sum(self.confs) / len(self.confs) if self.confs else 0.0


def candidate_score(c: Candidate, cfg: RecognizerConfig) -> float:
    """Lower is better: length violations cost, confidence and plate-like
    structure help. Weights come from the config (`scoring`)."""
    bonus = cfg.structure_bonus if c.structure else 0.0
    return cfg.penalty_weight * c.penalty - c.mean_conf - bonus


def select_candidate(candidates: Sequence[Candidate],
                     cfg: Optional[RecognizerConfig] = None) -> Candidate:
    """Candidate with the lowest `candidate_score`; ties go to the earliest."""
    if not candidates:
        raise ValueError("no candidates to choose from")
    cfg = cfg if cfg is not None else RecognizerConfig()
    return min(candidates, key=lambda c: candidate_score(c, cfg))


def _read_row(row: np.ndarray, ocr: Any, cfg: RecognizerConfig,
              allowlist: str,
              extra_params: Optional[Dict[str, float]] = None) -> Tuple[str, float]:
    if cfg.engine == "readtext":
        return readtext_row(row, ocr, cfg, allowlist, extra_params)
    return recognize_row(row, ocr, cfg, allowlist)


def read_variant(gray: np.ndarray, layout: str, variant: str, ocr: Any,
                 cfg: RecognizerConfig) -> Candidate:
    """Read the plate with one preprocessing variant.

    Steps: cut the side margins (outer border) -> optional deskew -> split rows
    -> optional capped frame removal -> OCR. An empty head row of a two-row
    plate is retried once with the more sensitive `readtext_retry_params`.
    """
    if variant not in _VARIANT_FLAGS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    do_deskew, do_clean = _VARIANT_FLAGS[variant]
    img = crop_side_margins(gray, cfg.side_crop_frac)
    img = deskew(img, cfg) if do_deskew else img
    texts: List[str] = []
    confs: List[float] = []
    for index, row in enumerate(split_rows(img, layout)):
        head_of_square = layout == LAYOUT_TWO_ROW and index == 0
        if do_clean:
            row = remove_frame(
                row, cfg.frame_max_removed_frac if head_of_square else None)
        allow = row_allowlist(layout, index, cfg)
        text, conf = _read_row(row, ocr, cfg, allow)
        if not text and head_of_square and cfg.engine == "readtext":
            text, conf = _read_row(row, ocr, cfg, allow, cfg.readtext_retry_params)
        texts.append(text)
        confs.append(conf)
    return Candidate(variant, texts, confs, length_penalty(texts, layout, cfg),
                     structure_ok(texts, layout, cfg))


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
    best = select_candidate(read_candidates(plate, ocr, cfg), cfg)
    return RawText(rows=best.rows, row_conf=best.confs)


# ---------------------------------------------------------------- quality gate 2
def plate_format_ok(rows: Sequence[str], rcfg: RecognizerConfig) -> bool:
    """[2 digits][1-2 series][4-5 digits], separators dropped.

    Two rows are checked row by row (head row / number row), so the row break
    decides where the series ends ('59X1'+'123' is NOT '59X'+'1123'); a single
    row is checked as a whole. A shape check only (no character correction, that
    is Stage 4's job). Series letters are the letters of the OCR alphabet; the
    2nd series char may be a digit (59X1). The digit count comes from `number_len`.
    """
    letters = re.escape(series_letters(rcfg))
    if not letters:
        return False
    lo, hi = rcfg.number_len
    head = r"\d{2}[" + letters + r"](?:[" + letters + r"0-9])?"
    number = r"\d{" + f"{lo},{hi}" + "}"
    clean = [strip_separators(r) for r in rows]
    if len(clean) == 2:
        return (re.fullmatch(head, clean[0]) is not None
                and re.fullmatch(number, clean[1]) is not None)
    if len(clean) == 1:
        return re.fullmatch(head + number, clean[0]) is not None
    return False


def check_ocr_quality(raw: RawText, layout: str, rcfg: RecognizerConfig,
                      qcfg: QualityConfig) -> QualityResult:
    """Gate 2: is this OCR result complete and confident enough to keep?

    Reports the FIRST failing check:
      bad_length     rows not within head_len / number_len (7-9 characters in
                     total once '-' and '.' are dropped); an empty read lands here
      bad_format     does not look like [2 digits][1-2 series][4-5 digits]
                     (only when `check_format`; set it False to leave format
                     repair to Stage 4, e.g. '3OA' -> '30A')
      low_mean_conf  mean row confidence < `min_mean_conf`
      low_char_conf  weakest row confidence < `min_char_conf`
    The rows themselves are never modified; the caller decides what to do.
    """
    joined = "".join(strip_separators(r) for r in raw.rows)
    confs = list(raw.row_conf) or [0.0]
    mean_conf = sum(confs) / len(confs)
    metrics = {"chars": float(len(joined)), "mean_conf": mean_conf,
               "min_conf": min(confs)}
    if not qcfg.enabled:
        return QualityResult(True, "", metrics)
    if not joined or length_penalty(raw.rows, layout, rcfg) != 0:
        return QualityResult(False, REASON_BAD_LENGTH, metrics)
    if qcfg.check_format and not plate_format_ok(raw.rows, rcfg):
        return QualityResult(False, REASON_BAD_FORMAT, metrics)
    if mean_conf < qcfg.min_mean_conf:
        return QualityResult(False, REASON_LOW_MEAN_CONF, metrics)
    if min(confs) < qcfg.min_char_conf:
        return QualityResult(False, REASON_LOW_CHAR_CONF, metrics)
    return QualityResult(True, "", metrics)