"""config.py — typed loading of configs/config.yaml and the province table."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Tuple, Union

import yaml

from .schemas import LAYOUT_ONE_ROW, LAYOUT_TWO_ROW, LAYOUTS

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # vn-plate-recognition/
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


# Plate separators: Stage 4 re-inserts them, so OCR never has to read them.
SEPARATORS = "."
# EasyOCR `readtext` keyword arguments that may be tuned from the YAML.
READTEXT_PARAMS = frozenset({
    "text_threshold", "low_text", "link_threshold", "width_ths", "mag_ratio",
    "add_margin"})


# ---------------------------------------------------------------- sections
@dataclass(frozen=True)
class DetectorTrainConfig:
    """Hyperparameters for scripts/train_detector.py (YAML: detector.train)."""
    pretrained: str = "yolov8n-obb.pt"
    data: Path = PROJECT_ROOT / "configs" / "plate_data.yaml"
    epochs: int = 100
    batch: int = 16
    degrees: float = 10.0
    perspective: float = 0.0005
    fliplr: float = 0.0                      # mirrored plates never occur
    hsv_v: float = 0.5
    mosaic: float = 1.0


@dataclass(frozen=True)
class DetectorConfig:
    weights: Path
    imgsz: int = 640
    conf_threshold: float = 0.25
    min_area_px: float = 400.0
    device: str = "auto"                     # "auto" | "mps" | "cpu"
    train: DetectorTrainConfig = field(default_factory=DetectorTrainConfig)
    agnostic_nms: bool = True                # one plate = one detection across BSD/BSV
    # detector class name -> layout (BSD = long, one row; BSV = square, two rows)
    class_layouts: Dict[str, str] = field(
        default_factory=lambda: {"BSD": LAYOUT_ONE_ROW, "BSV": LAYOUT_TWO_ROW})


@dataclass(frozen=True)
class PreprocessConfig:
    layout_ratio_threshold: float = 2.5      # tau
    canvas: Dict[str, Tuple[int, int]] = field(
        default_factory=lambda: {"one_row": (520, 112), "two_row": (360, 220)})
    bilateral_d: int = 7
    bilateral_sigma_color: float = 40.0
    bilateral_sigma_space: float = 40.0
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (4, 4)
    unsharp_sigma: float = 1.0
    unsharp_amount: float = 0.6
    # Share of each side ignored when judging polarity (frame, black borders).
    polarity_margin: float = 0.15


@dataclass(frozen=True)
class RecognizerConfig:
    alphabet: str = "0123456789ABCDEFGHKLMNPRSTUVXYZ-."
    row_height: int = 72                     # rows are resized to this height
    border_pad: int = 12                     # white padding around the resized row
    engine: str = "readtext"                 # "readtext" | "recognize"
    # EasyOCR readtext tuning for short plate strings (see READTEXT_PARAMS).
    readtext_params: Dict[str, float] = field(default_factory=lambda: {
        "text_threshold": 0.5, "low_text": 0.3, "width_ths": 0.35,
        "add_margin": 0.05})
    # Overrides merged over `readtext_params` for ONE retry of an empty head
    # row (row 0 of a two-row plate): more sensitive, catches faint strokes.
    readtext_retry_params: Dict[str, float] = field(default_factory=lambda: {
        "text_threshold": 0.35, "low_text": 0.2})
    # Fragment filter applied before merging (fractions of row_height / aspect).
    frag_min_height_ratio: float = 0.45      # shorter boxes are dots/screws/dirt
    frag_min_area_ratio: float = 0.015       # boxes smaller than this share of the row area
    frag_edge_min_aspect: float = 0.22       # edge boxes thinner than w/h are frame
    frag_edge_center_frac: float = 0.06      # "edge" = box centre within this share of the width
    # Share of each side of the rectified plate cut off before reading (the
    # embossed outer border). Position-based, so a real thin '1' inside survives.
    side_crop_frac: float = 0.065
    # remove_frame may whiten at most this share of the row's ink (head row of a
    # two-row plate), so a row is never wiped to empty.
    frame_max_removed_frac: float = 0.20
    # Candidate score = penalty_weight * length_penalty - mean_conf
    #                   - structure_bonus (if the rows look like a plate).
    penalty_weight: float = 0.35
    structure_bonus: float = 0.2
    # Preprocessing variants tried per plate; the best reading is kept.
    # Names: plain, deskew, clean, deskew_clean (see recognizer.py).
    variants: Tuple[str, ...] = ("plain", "deskew", "deskew_clean")
    deskew_max_shear: float = 0.4
    deskew_step: float = 0.05
    # Plausible length of each row after dropping '-' and '.'.
    # two_row: row 1 = head (province + series), row 2 = number.
    # one_row: the single row is head + number.
    head_len: Tuple[int, int] = (3, 4)
    number_len: Tuple[int, int] = (4, 5)
    # Laplacian variance of the rectified plate below which the plate is
    # treated as unreadable (OCR skipped). 0 disables the gate.
    min_sharpness: float = 0.0

    @property
    def engine_allowlist(self) -> str:
        """Alphabet handed to EasyOCR: the plate alphabet without separators."""
        return "".join(c for c in self.alphabet if c not in SEPARATORS)


@dataclass(frozen=True)
class PlateLimits:
    """Geometry a plate of one layout must satisfy in the ORIGINAL image."""
    min_width: float
    min_height: float
    min_aspect: float            # w / h
    max_aspect: float


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds of the two quality gates (see preprocess.check_plate_quality
    and recognizer.check_ocr_quality). Defaults are starting points, not
    calibrated values: tune them with the reject statistics of the scripts."""
    enabled: bool = True
    # Keyed by layout; the YAML is keyed by detector class (BSD/BSV).
    limits: Dict[str, PlateLimits] = field(default_factory=lambda: {
        LAYOUT_ONE_ROW: PlateLimits(100.0, 24.0, 3.0, 6.5),    # BSD, ~4.7:1
        LAYOUT_TWO_ROW: PlateLimits(50.0, 38.0, 1.0, 2.2),     # BSV, ~1.4:1
    })
    min_blur_score: float = 45.0     # Laplacian variance at native resolution
    edge_margin_px: int = 4          # corners closer than this to the border = clipped
    min_mean_conf: float = 0.40      # mean OCR row confidence
    # EasyOCR gives a score per fragment, not per character, so this is applied
    # to the weakest ROW (the finest granularity RawText carries).
    min_char_conf: float = 0.25
    check_format: bool = True        # also require [2 digits][1-2 series][4-5 digits]


@dataclass(frozen=True)
class PostprocessConfig:
    series_letters: str = "ABCDEFGHKLMNPRSTUVXYZ"
    province_codes: FrozenSet[str] = frozenset()   # loaded from JSON
    min_confidence: float = 0.50
    number_len: Tuple[int, int] = (4, 5)


@dataclass(frozen=True)
class Config:
    detector: DetectorConfig
    preprocess: PreprocessConfig
    recognizer: RecognizerConfig
    postprocess: PostprocessConfig
    root: Path = PROJECT_ROOT
    quality: QualityConfig = field(default_factory=QualityConfig)   # last: keeps old positional calls valid


# ---------------------------------------------------------------- helpers
def _resolve(p: Union[str, Path], root: Path) -> Path:
    """Relative paths in the YAML are relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else (root / p)


def _load_provinces(path: Path) -> FrozenSet[str]:
    with open(path, "r", encoding="utf-8") as f:
        codes = json.load(f)
    return frozenset(str(c).zfill(2) for c in codes)


def _validate_train(t: DetectorTrainConfig) -> None:
    if t.epochs < 1 or t.batch < 1:
        raise ValueError("detector.train.epochs and batch must be >= 1")
    for name in ("fliplr", "hsv_v", "mosaic"):
        if not 0.0 <= getattr(t, name) <= 1.0:
            raise ValueError(f"detector.train.{name} must be in [0, 1]")
    if not 0.0 <= t.degrees <= 180.0:
        raise ValueError("detector.train.degrees must be in [0, 180]")
    if not 0.0 <= t.perspective <= 0.001:
        raise ValueError("detector.train.perspective must be in [0, 0.001]")


def _validate_quality(q: QualityConfig) -> None:
    for layout in LAYOUTS:
        lim = q.limits.get(layout)
        if lim is None:
            raise ValueError(f"quality.limits missing layout '{layout}'")
        if lim.min_width < 0 or lim.min_height < 0:
            raise ValueError("quality min_width/min_height must be >= 0")
        if not 0 < lim.min_aspect <= lim.max_aspect:
            raise ValueError("quality aspect_ratio must satisfy 0 < min <= max")
    if q.min_blur_score < 0 or q.edge_margin_px < 0:
        raise ValueError("quality.min_blur_score and edge_margin_px must be >= 0")
    for name in ("min_mean_conf", "min_char_conf"):
        if not 0.0 <= getattr(q, name) <= 1.0:
            raise ValueError(f"quality.{name} must be in [0, 1]")


def _validate(cfg: Config) -> None:
    pre = cfg.preprocess
    for name in LAYOUTS:
        if name not in pre.canvas:
            raise ValueError(f"preprocess.canvas missing layout '{name}'")
    if pre.layout_ratio_threshold <= 1.0:
        raise ValueError("layout_ratio_threshold must be > 1")
    if not 0.0 <= pre.polarity_margin < 0.5:
        raise ValueError("preprocess.polarity_margin must be in [0, 0.5)")
    if not 0.0 <= cfg.detector.conf_threshold <= 1.0:
        raise ValueError("detector.conf_threshold must be in [0, 1]")
    _validate_train(cfg.detector.train)
    for name, layout in cfg.detector.class_layouts.items():
        if layout not in LAYOUTS:
            raise ValueError(f"detector.class_layouts['{name}'] must be one of {LAYOUTS}")
    rec = cfg.recognizer
    if rec.engine not in ("readtext", "recognize"):
        raise ValueError("recognizer.engine must be 'readtext' or 'recognize'")
    if not rec.variants:
        raise ValueError("recognizer.variants must not be empty")
    for name in ("head_len", "number_len"):
        lo, hi = getattr(rec, name)
        if not 1 <= lo <= hi:
            raise ValueError(f"recognizer.{name} must satisfy 1 <= min <= max")
    if rec.min_sharpness < 0 or rec.deskew_max_shear < 0 or rec.deskew_step <= 0:
        raise ValueError("recognizer sharpness/deskew values out of range")
    if rec.row_height < 1 or rec.border_pad < 0:
        raise ValueError("recognizer.row_height must be >= 1 and border_pad >= 0")
    unknown = set(rec.readtext_params) - READTEXT_PARAMS
    if unknown:
        raise ValueError(f"unknown recognizer.readtext keys: {sorted(unknown)}")
    if not 0.0 <= rec.frag_min_height_ratio <= 1.0 or rec.frag_edge_min_aspect < 0:
        raise ValueError("recognizer.fragment_filter values out of range")
    if (not 0.0 <= rec.frag_min_area_ratio < 1.0
            or not 0.0 <= rec.frag_edge_center_frac < 0.5):
        raise ValueError("recognizer.fragment_filter area/edge values out of range")
    if not 0.0 <= rec.side_crop_frac < 0.5:
        raise ValueError("recognizer.side_crop_frac must be in [0, 0.5)")
    if not 0.0 <= rec.frame_max_removed_frac <= 1.0:
        raise ValueError("recognizer.frame_max_removed_frac must be in [0, 1]")
    unknown_retry = set(rec.readtext_retry_params) - READTEXT_PARAMS
    if unknown_retry:
        raise ValueError(f"unknown recognizer.readtext_retry keys: {sorted(unknown_retry)}")
    if rec.penalty_weight < 0 or rec.structure_bonus < 0:
        raise ValueError("recognizer.scoring weights must be >= 0")
    if not 0.0 <= cfg.postprocess.min_confidence <= 1.0:
        raise ValueError("postprocess.min_confidence must be in [0, 1]")
    if not cfg.postprocess.province_codes:
        raise ValueError("province code table is empty")
    _validate_quality(cfg.quality)


def _load_quality(q: dict, class_layouts: Dict[str, str]) -> QualityConfig:
    """Parse the `quality` section; `limits` is keyed by detector class name."""
    defaults = QualityConfig()
    limits = dict(defaults.limits)
    for cls_name, lim in (q.get("limits") or {}).items():
        layout = class_layouts.get(str(cls_name))
        if layout is None:
            raise ValueError(f"quality.limits: class '{cls_name}' not in detector.class_layouts")
        if layout not in limits:
            raise ValueError(f"detector.class_layouts['{cls_name}'] must be one of {LAYOUTS}")
        base = limits[layout]
        lo, hi = lim.get("aspect_ratio", (base.min_aspect, base.max_aspect))
        limits[layout] = PlateLimits(
            min_width=float(lim.get("min_width", base.min_width)),
            min_height=float(lim.get("min_height", base.min_height)),
            min_aspect=float(lo), max_aspect=float(hi))
    return QualityConfig(
        enabled=bool(q.get("enabled", defaults.enabled)),
        limits=limits,
        min_blur_score=float(q.get("min_blur_score", defaults.min_blur_score)),
        edge_margin_px=int(q.get("edge_margin_px", defaults.edge_margin_px)),
        min_mean_conf=float(q.get("min_mean_conf", defaults.min_mean_conf)),
        min_char_conf=float(q.get("min_char_conf", defaults.min_char_conf)),
        check_format=bool(q.get("check_format", defaults.check_format)),
    )


# ---------------------------------------------------------------- public API
def load_config(path: Optional[Union[str, Path]] = None) -> Config:
    """Read the YAML file and return a validated, typed Config."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    root = PROJECT_ROOT
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    d = raw["detector"]
    t = d.get("train") or {}
    train = DetectorTrainConfig(
        pretrained=str(t.get("pretrained", "yolov8n-obb.pt")),
        data=_resolve(t.get("data", "configs/plate_data.yaml"), root),
        epochs=int(t.get("epochs", 100)),
        batch=int(t.get("batch", 16)),
        degrees=float(t.get("degrees", 10.0)),
        perspective=float(t.get("perspective", 0.0005)),
        fliplr=float(t.get("fliplr", 0.0)),
        hsv_v=float(t.get("hsv_v", 0.5)),
        mosaic=float(t.get("mosaic", 1.0)),
    )
    detector = DetectorConfig(
        weights=_resolve(d["weights"], root),
        imgsz=int(d.get("imgsz", 640)),
        conf_threshold=float(d.get("conf_threshold", 0.25)),
        min_area_px=float(d.get("min_area_px", 400)),
        device=str(d.get("device", "auto")),
        train=train,
        agnostic_nms=bool(d.get("agnostic_nms", True)),
        class_layouts={str(k): str(v) for k, v in
                       (d.get("class_layouts") or
                        {"BSD": LAYOUT_ONE_ROW, "BSV": LAYOUT_TWO_ROW}).items()},
    )

    p = raw["preprocess"]
    canvas = {k: (int(v[0]), int(v[1])) for k, v in p["canvas"].items()}
    bil, cla, uns = p.get("bilateral", {}), p.get("clahe", {}), p.get("unsharp", {})
    preprocess = PreprocessConfig(
        layout_ratio_threshold=float(p.get("layout_ratio_threshold", 2.5)),
        canvas=canvas,
        bilateral_d=int(bil.get("d", 7)),
        bilateral_sigma_color=float(bil.get("sigma_color", 40)),
        bilateral_sigma_space=float(bil.get("sigma_space", 40)),
        clahe_clip_limit=float(cla.get("clip_limit", 2.0)),
        clahe_tile_grid=tuple(cla.get("tile_grid", (4, 4))),
        unsharp_sigma=float(uns.get("sigma", 1.0)),
        unsharp_amount=float(uns.get("amount", 0.6)),
        polarity_margin=float(p.get("polarity_margin", 0.15)),
    )

    r = raw["recognizer"]
    ds = r.get("deskew", {})
    ff = r.get("fragment_filter", {})
    sc = r.get("scoring", {})
    defaults = RecognizerConfig()
    recognizer = RecognizerConfig(
        alphabet=str(r["alphabet"]),
        row_height=int(r.get("row_height", defaults.row_height)),
        border_pad=int(r.get("border_pad", defaults.border_pad)),
        engine=str(r.get("engine", defaults.engine)),
        readtext_params={str(k): float(v) for k, v in
                         (r.get("readtext") or defaults.readtext_params).items()},
        readtext_retry_params={str(k): float(v) for k, v in
                               (r.get("readtext_retry") or defaults.readtext_retry_params).items()},
        frag_min_height_ratio=float(ff.get("min_height_ratio", defaults.frag_min_height_ratio)),
        frag_min_area_ratio=float(ff.get("min_area_ratio", defaults.frag_min_area_ratio)),
        frag_edge_min_aspect=float(ff.get("edge_min_aspect", defaults.frag_edge_min_aspect)),
        frag_edge_center_frac=float(ff.get("edge_center_frac", defaults.frag_edge_center_frac)),
        side_crop_frac=float(r.get("side_crop_frac", defaults.side_crop_frac)),
        frame_max_removed_frac=float(r.get("frame_max_removed_frac", defaults.frame_max_removed_frac)),
        penalty_weight=float(sc.get("penalty_weight", defaults.penalty_weight)),
        structure_bonus=float(sc.get("structure_bonus", defaults.structure_bonus)),
        variants=tuple(str(v) for v in r.get("variants", defaults.variants)),
        deskew_max_shear=float(ds.get("max_shear", defaults.deskew_max_shear)),
        deskew_step=float(ds.get("step", defaults.deskew_step)),
        head_len=tuple(int(v) for v in r.get("head_len", defaults.head_len)),
        number_len=tuple(int(v) for v in r.get("number_len", defaults.number_len)),
        min_sharpness=float(r.get("min_sharpness", defaults.min_sharpness)),
    )

    q = raw["postprocess"]
    postprocess = PostprocessConfig(
        series_letters=str(q["series_letters"]),
        province_codes=_load_provinces(_resolve(q["province_codes"], root)),
        min_confidence=float(q.get("min_confidence", 0.50)),
        number_len=tuple(int(v) for v in q.get("number_len", PostprocessConfig().number_len)),
    )

    quality = _load_quality(raw.get("quality") or {}, detector.class_layouts)

    cfg = Config(detector, preprocess, recognizer, postprocess, root, quality)
    _validate(cfg)
    lo, hi = cfg.postprocess.number_len
    if not 1 <= lo <= hi:
        raise ValueError("postprocess.number_len must satisfy 1 <= min <= max")
    return cfg


def select_device(preference: str = "auto") -> str:
    """Return 'mps' (Apple GPU) if available, else 'cpu'. Used by detector only;
    PaddlePaddle always runs on CPU on macOS."""
    if preference != "auto":
        return preference
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"