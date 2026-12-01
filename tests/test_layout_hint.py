"""Layout from Stage 1 (BSD/BSV): schema, config, detector, preprocess."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vnplate.config import DetectorConfig, PreprocessConfig, load_config
from vnplate.detector import detect_plates
from vnplate.preprocess import preprocess_plate, resolve_layout
from vnplate.schemas import Detection

LONG = np.array([[100, 100], [530, 100], [530, 143], [100, 143]], np.float32)   # ratio ~10
SQUARE = np.array([[100, 100], [240, 100], [240, 200], [100, 200]], np.float32)  # ratio 1.4
PRE = PreprocessConfig()


# ---------------------------------------------------------------- schema
def test_detection_layout_is_optional_and_validated():
    corners = np.zeros((4, 2))
    assert Detection(corners, 0.9).layout is None
    assert Detection(corners, 0.9, layout="one_row").layout == "one_row"
    with pytest.raises(ValueError):
        Detection(corners, 0.9, layout="three_row")


# ---------------------------------------------------------------- config
def test_config_loads_class_layouts_and_recognizer_options():
    cfg = load_config()
    assert cfg.detector.class_layouts == {"BSD": "one_row", "BSV": "two_row"}
    assert cfg.recognizer.engine == "readtext"
    assert cfg.recognizer.variants == ("plain", "deskew", "deskew_clean")
    assert cfg.recognizer.head_len == (3, 4) and cfg.recognizer.number_len == (4, 5)
    assert cfg.recognizer.min_sharpness == 0.0
    assert cfg.preprocess.canvas == {"one_row": (520, 112), "two_row": (360, 220)}
    assert cfg.preprocess.polarity_margin == 0.15
    assert (cfg.recognizer.row_height, cfg.recognizer.border_pad) == (72, 12)
    assert cfg.recognizer.readtext_params == {"text_threshold": 0.6, "low_text": 0.3, "width_ths": 1.0}
    assert (cfg.recognizer.frag_min_height_ratio, cfg.recognizer.frag_edge_min_aspect) == (0.5, 0.15)
    assert (cfg.recognizer.penalty_weight, cfg.recognizer.structure_bonus) == (0.35, 0.2)


def _write_cfg(tmp_path, old, new):
    text = (Path(__file__).resolve().parents[1] / "configs" / "config.yaml").read_text()
    assert old in text
    p = tmp_path / "c.yaml"
    p.write_text(text.replace(old, new))
    return p


@pytest.mark.parametrize("old,new", [
    ("BSD: one_row", "BSD: three_row"),
    ("engine: readtext", "engine: paddle"),
    ("variants: [plain, deskew, deskew_clean]", "variants: []"),
    ("head_len: [3, 4]", "head_len: [5, 4]"),
    ("readtext: {text_threshold: 0.6, low_text: 0.3, width_ths: 1.0}", "readtext: {text_thresh: 0.6}"),
    ("polarity_margin: 0.15", "polarity_margin: 0.6"),
    ("penalty_weight: 0.35", "penalty_weight: -1"),
])
def test_config_rejects_bad_values(tmp_path, old, new):
    with pytest.raises(ValueError):
        load_config(_write_cfg(tmp_path, old, new))


# ---------------------------------------------------------------- preprocess
def test_resolve_layout_hint_wins_over_ratio():
    from vnplate.utils.geometry import order_corners
    long_pts, square_pts = order_corners(LONG), order_corners(SQUARE)
    assert resolve_layout(long_pts, 2.5) == "one_row"
    assert resolve_layout(square_pts, 2.5) == "two_row"
    assert resolve_layout(long_pts, 2.5, "two_row") == "two_row"
    assert resolve_layout(square_pts, 2.5, "one_row") == "one_row"
    with pytest.raises(ValueError):
        resolve_layout(long_pts, 2.5, "three_row")


def test_resolve_layout_still_rejects_a_degenerate_quad():
    flat = np.array([[0, 0], [10, 0], [10, 0], [0, 0]], np.float32)
    with pytest.raises(ValueError):
        resolve_layout(flat, 2.5, "one_row")


def test_preprocess_uses_the_hint_for_the_canvas():
    img = np.random.RandomState(0).randint(0, 255, (400, 700, 3), dtype=np.uint8)
    assert preprocess_plate(img, SQUARE, PRE).layout == "two_row"
    out = preprocess_plate(img, SQUARE, PRE, layout_hint="one_row")
    w, h = PRE.canvas["one_row"]
    assert out.layout == "one_row" and out.rect.shape[:2] == (h, w)
    out = preprocess_plate(img, LONG, PRE, layout_hint="two_row")
    w, h = PRE.canvas["two_row"]
    assert out.layout == "two_row" and out.rect.shape[:2] == (h, w)


# ---------------------------------------------------------------- detector
def _result(quads, confs, cls=None, names=None):
    obb = SimpleNamespace(xyxyxyxy=np.asarray(quads, np.float32).reshape(-1, 4, 2),
                          conf=np.asarray(confs, np.float32))
    if cls is not None:
        obb.cls = np.asarray(cls)
    return SimpleNamespace(obb=obb, names=names)


class FakeModel:
    def __init__(self, result):
        self.result = result

    def predict(self, image, **kwargs):
        return [self.result]


DET = DetectorConfig(weights=Path("w.pt"), device="cpu", min_area_px=100.0)
IMG = np.zeros((300, 300, 3), np.uint8)


def test_detect_plates_maps_class_to_layout():
    res = _result([LONG, SQUARE], [0.9, 0.8], cls=[0, 1], names={0: "BSD", 1: "BSV"})
    dets = detect_plates(IMG, FakeModel(res), DET)
    assert [d.layout for d in dets] == ["one_row", "two_row"]


def test_detect_plates_keeps_layout_aligned_after_sorting_and_filtering():
    tiny = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], np.float32)
    res = _result([tiny, SQUARE, LONG], [0.99, 0.6, 0.9], cls=[0, 1, 0],
                  names={0: "BSD", 1: "BSV"})
    dets = detect_plates(IMG, FakeModel(res), DET)      # tiny is dropped, sorted by conf
    assert [(round(d.conf, 1), d.layout) for d in dets] == [(0.9, "one_row"), (0.6, "two_row")]


@pytest.mark.parametrize("cls,names", [
    (None, {0: "BSD"}),                  # model without class output
    ([0, 1], None),                      # no names
    ([0, 1], {0: "plate", 1: "other"}),  # names not in class_layouts
    ([0], {0: "BSD"}),                   # length mismatch
])
def test_detect_plates_unknown_class_gives_no_hint(cls, names):
    res = _result([LONG, SQUARE], [0.9, 0.8], cls=cls, names=names)
    assert [d.layout for d in detect_plates(IMG, FakeModel(res), DET)] == [None, None]


def test_detect_plates_names_as_list():
    res = _result([LONG], [0.9], cls=[1], names=["BSD", "BSV"])
    assert detect_plates(IMG, FakeModel(res), DET)[0].layout == "two_row"