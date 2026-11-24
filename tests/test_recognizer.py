import sys
import types

import cv2
import numpy as np
import pytest

from vnplate.config import RecognizerConfig
from vnplate.recognizer import (
    Candidate, deskew, estimate_shear, find_row_split, keep_only, length_penalty,
    load_recognizer, merge_fragments, pad_border, read_candidates, read_plate,
    read_variant, remove_frame, resize_keep_ratio, select_candidate,
    sharpness, shear_image, split_rows,
)
from vnplate.schemas import LAYOUT_ONE_ROW, LAYOUT_TWO_ROW, PlateImage, RawText

DEFAULT = RecognizerConfig()
# Legacy behaviour: recognition-only engine, a single plain reading.
CFG = RecognizerConfig(engine="recognize", variants=("plain",))


# ---------------------------------------------------------------- fakes
def frag(text, conf, x=0):
    """One EasyOCR result item: (bbox, text, confidence)."""
    return ([[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]], text, conf)


class FakeOCR:
    """Scripted outputs, one per call (recognize or readtext); records calls."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def _next(self, method, image, kwargs):
        self.calls.append((image, kwargs, method))
        return self.outputs[len(self.calls) - 1]

    def recognize(self, image, **kwargs):
        return self._next("recognize", image, kwargs)

    def readtext(self, image, **kwargs):
        return self._next("readtext", image, kwargs)


def make_plate(gray, layout, rect=None):
    if rect is None:
        rect = np.zeros((*gray.shape, 3), dtype=np.uint8)
    return PlateImage(rect=rect, gray=gray, layout=layout)


def white(h=220, w=940):
    return np.full((h, w), 255, dtype=np.uint8)


def two_row_gray(gap=(170, 230), h=400, w=560):
    g = np.full((h, w), 255, dtype=np.uint8)
    g[40:gap[0], 60:500] = 0
    g[gap[1]:h - 40, 60:500] = 0
    return g


def bars(h=200, w=400, lean=0.0):
    """Black vertical bars on white; `lean` > 0 leans them to the right."""
    g = np.full((h, w), 255, dtype=np.uint8)
    for x in range(60, w - 60, 50):
        g[20:h - 20, x:x + 12] = 0
    return g if lean == 0 else shear_image(g, -lean, 255)[:, :]


# ---------------------------------------------------------------- helpers
def test_keep_only_filters_alphabet():
    assert keep_only("59-X1 !?", DEFAULT.alphabet) == "59-X1"
    assert keep_only("", DEFAULT.alphabet) == ""
    assert keep_only("abc", DEFAULT.alphabet) == ""


def test_resize_keep_ratio():
    out = resize_keep_ratio(np.zeros((220, 940), dtype=np.uint8), 48)
    assert out.shape == (48, round(940 * 48 / 220))


def test_resize_rejects_empty():
    with pytest.raises(ValueError):
        resize_keep_ratio(np.zeros((0, 10), dtype=np.uint8), 48)


def test_pad_border():
    out = pad_border(np.zeros((10, 20), dtype=np.uint8), 6, 255)
    assert out.shape == (22, 32) and out[0, 0] == 255 and out[6, 6] == 0


def test_merge_fragments():
    assert merge_fragments([]) == ("", 0.0)
    text, conf = merge_fragments([frag("X1", 0.7, x=80), frag("59", 0.9, x=10)])
    assert text == "59X1" and conf == pytest.approx(0.8)
    assert merge_fragments([frag("5", float("nan"))])[1] == 0.0
    assert merge_fragments([frag("5", 1.7)])[1] == 1.0


# ---------------------------------------------------------------- split_rows
def test_split_one_row_returns_whole_plate():
    g = white()
    rows = split_rows(g, LAYOUT_ONE_ROW)
    assert len(rows) == 1 and rows[0].shape == g.shape


def test_split_two_rows_cuts_inside_gap():
    g = two_row_gray(gap=(170, 230))
    y = find_row_split(g)
    assert 170 <= y <= 230
    top, bottom = split_rows(g, LAYOUT_TWO_ROW)
    assert top.shape[0] + bottom.shape[0] == 400 and top.shape[0] == y


def test_split_blank_plate_falls_back_to_middle():
    assert find_row_split(np.full((400, 560), 255, dtype=np.uint8)) == 200


def test_split_unknown_layout_and_tiny_plate():
    with pytest.raises(ValueError):
        split_rows(white(10, 10), "three_row")
    with pytest.raises(ValueError):
        split_rows(white(1, 10), LAYOUT_TWO_ROW)


# ---------------------------------------------------------------- engine "recognize" (legacy)
def test_read_plate_recognize_engine_one_row():
    ocr = FakeOCR([[frag("30A-123.45", 0.93)]])
    raw = read_plate(make_plate(white(), LAYOUT_ONE_ROW), ocr, CFG)
    assert isinstance(raw, RawText)
    assert raw.rows == ["30A-123.45"] and raw.row_conf == [pytest.approx(0.93)]
    img, kwargs, method = ocr.calls[0]
    assert method == "recognize"
    assert kwargs == {"allowlist": CFG.alphabet, "detail": 1}
    assert img.ndim == 2 and img.dtype == np.uint8
    assert img.shape[0] == CFG.row_height + 2 * CFG.border_pad


def test_read_plate_recognize_engine_two_rows_top_first():
    ocr = FakeOCR([[frag("59-X1", 0.9)], [frag("123.45", 0.8)]])
    raw = read_plate(make_plate(two_row_gray(), LAYOUT_TWO_ROW), ocr, CFG)
    assert raw.rows == ["59-X1", "123.45"] and len(ocr.calls) == 2


# ---------------------------------------------------------------- engine "readtext"
def test_readtext_engine_passes_gray_row_and_allowlist():
    cfg = RecognizerConfig(variants=("plain",))
    ocr = FakeOCR([[frag("59-L1", 0.9)], [frag("219.01", 0.8)]])
    g = two_row_gray()
    raw = read_plate(make_plate(g, LAYOUT_TWO_ROW), ocr, cfg)
    assert raw.rows == ["59-L1", "219.01"]
    top, _ = split_rows(g, LAYOUT_TWO_ROW)
    img, kwargs, method = ocr.calls[0]
    assert method == "readtext" and img.ndim == 2
    assert img.shape == top.shape                       # no resize / padding
    assert kwargs == {"allowlist": cfg.alphabet, "detail": 1}


def test_read_plate_uppercases_filters_and_sorts_fragments():
    cfg = RecognizerConfig(variants=("plain",))
    ocr = FakeOCR([[frag("45", 0.6, x=90), frag(" 30a-123,", 0.6, x=5)]])
    raw = read_plate(make_plate(white(), LAYOUT_ONE_ROW), ocr, cfg)
    assert raw.rows == ["30A-12345"]


def test_read_plate_empty_ocr_result():
    raw = read_plate(make_plate(white(), LAYOUT_ONE_ROW), FakeOCR([[]]), CFG)
    assert raw.rows == [""] and raw.row_conf == [0.0]


def test_read_plate_rejects_bad_input():
    ocr = FakeOCR([[]])
    plate = make_plate(white(), LAYOUT_ONE_ROW)
    with pytest.raises(ValueError):
        read_plate(plate, None, CFG)
    bad = make_plate(white(), LAYOUT_ONE_ROW)
    bad.gray = white().astype(np.float32)
    with pytest.raises(ValueError):
        read_plate(bad, ocr, CFG)
    with pytest.raises(ValueError):
        read_plate(plate, ocr, RecognizerConfig(engine="paddle"))
    with pytest.raises(ValueError):
        read_plate(plate, ocr, RecognizerConfig(variants=()))
    with pytest.raises(ValueError):
        read_variant(white(), LAYOUT_ONE_ROW, "sepia", ocr, DEFAULT)


# ---------------------------------------------------------------- length rule
@pytest.mark.parametrize("rows,layout,expected", [
    (["59-L1", "219.01"], LAYOUT_TWO_ROW, 0),
    (["51F", "123.45"], LAYOUT_TWO_ROW, 0),          # square car plate, 3-char head
    (["59L7", "121901"], LAYOUT_TWO_ROW, 1),         # number one char too long
    (["62", "50"], LAYOUT_TWO_ROW, 1 + 2),
    (["", ""], LAYOUT_TWO_ROW, 3 + 4),
    (["30A-123.45"], LAYOUT_ONE_ROW, 0),
    (["30A-1234"], LAYOUT_ONE_ROW, 0),
    (["30A-12"], LAYOUT_ONE_ROW, 2),
    (["30A-123.456"], LAYOUT_ONE_ROW, 0),            # 9 chars, still plausible
    (["30A-123.4567"], LAYOUT_ONE_ROW, 1),
    (["59L1"], LAYOUT_TWO_ROW, 4 + 5),               # wrong number of rows
])
def test_length_penalty(rows, layout, expected):
    assert length_penalty(rows, layout, DEFAULT) == expected


def test_select_candidate_prefers_length_then_conf_then_order():
    a = Candidate("plain", ["x"], [0.9], penalty=2)
    b = Candidate("deskew", ["y"], [0.4], penalty=0)
    c = Candidate("clean", ["z"], [0.7], penalty=0)
    assert select_candidate([a, b, c]).variant == "clean"      # same penalty -> conf
    d = Candidate("later", ["w"], [0.7], penalty=0)
    assert select_candidate([c, d]).variant == "clean"         # full tie -> earliest
    with pytest.raises(ValueError):
        select_candidate([])


def test_read_plate_keeps_the_variant_with_a_plausible_length():
    cfg = RecognizerConfig(variants=("plain", "deskew"))
    ocr = FakeOCR([
        [frag("59L7", 0.9)], [frag("121901", 0.9)],      # plain: number too long
        [frag("59-L1", 0.6)], [frag("21901", 0.6)],      # deskew: fits the grammar
    ])
    g = two_row_gray()
    raw = read_plate(make_plate(g, LAYOUT_TWO_ROW), ocr, cfg)
    assert raw.rows == ["59-L1", "21901"]
    assert len(ocr.calls) == 4


def test_read_candidates_returns_every_variant():
    cfg = RecognizerConfig(variants=("plain", "clean", "deskew_clean"))
    ocr = FakeOCR([[frag("30A-123.45", 0.9)]] * 3)
    cands = read_candidates(make_plate(white(), LAYOUT_ONE_ROW), ocr, cfg)
    assert [c.variant for c in cands] == ["plain", "clean", "deskew_clean"]
    assert all(c.penalty == 0 for c in cands)


# ---------------------------------------------------------------- sharpness gate
def test_sharpness_orders_sharp_above_blurry():
    sharp = bars()
    blurry = cv2.GaussianBlur(sharp, (0, 0), 6)
    assert sharpness(sharp) > sharpness(blurry) > 0
    assert sharpness(cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)) == pytest.approx(sharpness(sharp))


def test_blurry_plate_is_skipped_without_calling_ocr():
    cfg = RecognizerConfig(min_sharpness=50.0)
    ocr = FakeOCR([])
    flat = np.full((400, 560, 3), 128, dtype=np.uint8)
    raw = read_plate(make_plate(two_row_gray(), LAYOUT_TWO_ROW, rect=flat), ocr, cfg)
    assert raw.rows == ["", ""] and raw.row_conf == [0.0, 0.0]
    assert ocr.calls == []


def test_sharp_plate_passes_the_gate():
    cfg = RecognizerConfig(min_sharpness=50.0, variants=("plain",))
    g = two_row_gray()
    rect = cv2.cvtColor(bars(400, 560), cv2.COLOR_GRAY2BGR)
    ocr = FakeOCR([[frag("59-L1", 0.9)], [frag("219.01", 0.9)]])
    raw = read_plate(make_plate(g, LAYOUT_TWO_ROW, rect=rect), ocr, cfg)
    assert raw.rows == ["59-L1", "219.01"]


# ---------------------------------------------------------------- frame removal
def test_remove_frame_deletes_edge_strokes_but_keeps_characters():
    row = np.full((100, 400), 255, dtype=np.uint8)
    row[5:95, 0:6] = 0            # frame stroke on the left edge
    row[5:95, 394:400] = 0        # ... and on the right edge
    row[20:80, 150:170] = 0       # a character in the middle
    out = remove_frame(row)
    assert out[50, 2] == 255 and out[50, 397] == 255
    assert out[50, 160] == 0
    assert row[50, 2] == 0        # input untouched


def test_remove_frame_deletes_long_horizontal_strokes():
    row = np.full((100, 400), 255, dtype=np.uint8)
    row[0:4, 10:390] = 0
    row[30:70, 100:120] = 0
    out = remove_frame(row)
    assert out[1, 200] == 255 and out[50, 110] == 0


# ---------------------------------------------------------------- deskew
def test_estimate_shear_upright_is_zero():
    assert estimate_shear(bars(), 0.4, 0.05) == 0.0


@pytest.mark.parametrize("lean", [0.15, 0.25, -0.2])
def test_estimate_shear_recovers_the_lean(lean):
    assert estimate_shear(bars(lean=lean), 0.4, 0.05) == pytest.approx(lean, abs=0.051)


def test_deskew_straightens_and_leaves_upright_plates_alone():
    g = bars()
    assert deskew(g, DEFAULT) is g
    slanted = bars(lean=0.25)
    out = deskew(slanted, DEFAULT)
    assert out.shape[0] == slanted.shape[0]
    assert estimate_shear(out, 0.4, 0.05) == pytest.approx(0.0, abs=0.051)


def test_estimate_shear_tiny_image():
    assert estimate_shear(np.zeros((5, 5), dtype=np.uint8), 0.4, 0.05) == 0.0


# ---------------------------------------------------------------- loader
def test_load_recognizer_uses_easyocr_reader(monkeypatch):
    created = {}

    class FakeReader:
        def __init__(self, langs, gpu, verbose):
            created.update(langs=langs, gpu=gpu, verbose=verbose)

    fake = types.ModuleType("easyocr")
    fake.Reader = FakeReader
    monkeypatch.setitem(sys.modules, "easyocr", fake)
    assert isinstance(load_recognizer(), FakeReader)
    assert created == {"langs": ["en"], "gpu": False, "verbose": False}


def test_load_recognizer_without_easyocr(monkeypatch):
    monkeypatch.setitem(sys.modules, "easyocr", None)
    with pytest.raises(ImportError):
        load_recognizer()