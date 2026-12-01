import sys
import types

import cv2
import numpy as np
import pytest

from vnplate.config import RecognizerConfig
from vnplate.recognizer import (
    Candidate, FragmentFilter, candidate_score, crop_side_margins, deskew,
    estimate_shear,
    find_row_split, keep_only, length_penalty, load_recognizer, merge_fragments,
    pad_border, read_candidates, read_plate, read_variant, readtext_row,
    remove_frame, resize_keep_ratio, row_allowlist, select_candidate, sharpness,
    shear_image, split_rows, structure_ok,
)
from vnplate.schemas import LAYOUT_ONE_ROW, LAYOUT_TWO_ROW, PlateImage, RawText

DEFAULT = RecognizerConfig()
# Legacy behaviour: recognition-only engine, a single plain reading.
CFG = RecognizerConfig(engine="recognize", variants=("plain",))


# ---------------------------------------------------------------- fakes
def frag(text, conf, x=0):
    """One EasyOCR result item: (bbox, text, confidence)."""
    return ([[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]], text, conf)


def box(text, conf, x=60, w=100, y=10, h=50):
    """A character-sized EasyOCR box on a 72 px row (survives the fragment filter)."""
    return ([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], text, conf)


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
    assert raw.rows == ["30A12345"] and raw.row_conf == [pytest.approx(0.93)]   # no '-' '.'
    img, kwargs, method = ocr.calls[0]
    assert method == "recognize"
    assert kwargs == {"allowlist": CFG.engine_allowlist, "detail": 1}
    assert img.ndim == 2 and img.dtype == np.uint8
    assert img.shape[0] == CFG.row_height + 2 * CFG.border_pad


def test_read_plate_recognize_engine_two_rows_top_first():
    ocr = FakeOCR([[frag("59-X1", 0.9)], [frag("123.45", 0.8)]])
    raw = read_plate(make_plate(two_row_gray(), LAYOUT_TWO_ROW), ocr, CFG)
    assert raw.rows == ["59X1", "12345"] and len(ocr.calls) == 2


# ---------------------------------------------------------------- engine "readtext"
def test_readtext_engine_resizes_pads_and_passes_tuning():
    cfg = RecognizerConfig(variants=("plain",))
    ocr = FakeOCR([[box("59L1", 0.9)], [box("21901", 0.8)]])
    g = two_row_gray()
    raw = read_plate(make_plate(g, LAYOUT_TWO_ROW), ocr, cfg)
    assert raw.rows == ["59L1", "21901"]
    img, kwargs, method = ocr.calls[0]
    assert method == "readtext" and img.ndim == 2 and img.dtype == np.uint8
    assert img.shape[0] == cfg.row_height + 2 * cfg.border_pad        # 72 + 24
    assert img[0, 0] == 255 and img[-1, -1] == 255                    # white padding
    assert kwargs["detail"] == 1 and kwargs["allowlist"] == cfg.engine_allowlist
    for key, value in cfg.readtext_params.items():
        assert kwargs[key] == value
    assert ocr.calls[1][1]["allowlist"] == "0123456789"               # number row


def test_read_plate_uppercases_filters_and_sorts_fragments():
    cfg = RecognizerConfig(variants=("plain",))
    ocr = FakeOCR([[box("45", 0.6, x=200), box(" 30a-123,", 0.6, x=60)]])
    raw = read_plate(make_plate(white(), LAYOUT_ONE_ROW), ocr, cfg)
    assert raw.rows == ["30A12345"]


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
        [box("59L7", 0.7)], [box("121901", 0.7)],        # plain: number too long
        [box("59L1", 0.6)], [box("21901", 0.6)],         # deskew: fits the grammar
    ])
    g = two_row_gray()
    raw = read_plate(make_plate(g, LAYOUT_TWO_ROW), ocr, cfg)
    assert raw.rows == ["59L1", "21901"]
    assert len(ocr.calls) == 4


def test_read_candidates_returns_every_variant():
    cfg = RecognizerConfig(variants=("plain", "clean", "deskew_clean"))
    ocr = FakeOCR([[box("30A-123.45", 0.9)]] * 3)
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
    ocr = FakeOCR([[box("59L1", 0.9)], [box("21901", 0.9)]])
    raw = read_plate(make_plate(g, LAYOUT_TWO_ROW, rect=rect), ocr, cfg)
    assert raw.rows == ["59L1", "21901"]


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


# ---------------------------------------------------------------- fragment filter (bbox geometry)
GEOM = FragmentFilter(ref_height=72, left=12, right=312,
                      min_height_ratio=0.5, edge_min_aspect=0.15)


def bb(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


@pytest.mark.parametrize("bbox,keep", [
    (bb(100, 10, 40, 50), True),       # normal character
    (bb(100, 40, 8, 8), False),        # dot / screw: shorter than 0.5 * row_height
    (bb(100, 10, 40, 35), False),      # just under 36 px
    (bb(100, 10, 40, 36), True),       # exactly at the limit
    (bb(12, 8, 6, 56), False),         # frame: on the left edge and thin (w/h = 0.11)
    (bb(300, 8, 6, 56), False),        # frame: on the right edge and thin
    (bb(12, 8, 20, 56), True),         # edge but a real, wider character
    (bb(150, 8, 6, 56), True),         # thin but in the middle: a real '1'
    (bb(100, 10, 40, 0), False),       # degenerate box
])
def test_fragment_filter_keeps(bbox, keep):
    assert GEOM.keeps(bbox) is keep


def test_merge_fragments_with_geometry_drops_junk_before_merging():
    results = [
        (bb(12, 8, 6, 56), "1", 0.9),      # frame piece at the left edge
        (bb(40, 8, 40, 56), "59", 0.8),
        (bb(100, 45, 8, 8), "1", 0.9),     # dirt
        (bb(120, 8, 40, 56), "L1", 0.6),
    ]
    assert merge_fragments(results, GEOM) == ("59L1", pytest.approx(0.7))
    assert merge_fragments(results)[0] == "1591L1"          # no geometry: nothing dropped
    assert merge_fragments([results[0], results[2]], GEOM) == ("", 0.0)


def test_readtext_row_filters_the_frame_piece_end_to_end():
    row = np.full((100, 300), 255, dtype=np.uint8)               # -> 72 x 216, padded 96 x 240
    ocr = FakeOCR([[
        ([[12, 20], [18, 20], [18, 76], [12, 76]], "1", 0.9),   # at the content's left edge
        box("59L1", 0.8, x=40, w=100),
    ]])
    text, conf = readtext_row(row, ocr, DEFAULT)
    assert text == "59L1" and conf == pytest.approx(0.8)


# ---------------------------------------------------------------- allowlists
def test_engine_allowlist_has_no_separators():
    allow = DEFAULT.engine_allowlist
    assert "-" not in allow and "." not in allow
    assert set(allow) == set(DEFAULT.alphabet) - set("-.")


def test_row_allowlist_number_row_is_digits_only():
    assert row_allowlist(LAYOUT_TWO_ROW, 1, DEFAULT) == "0123456789"
    assert row_allowlist(LAYOUT_TWO_ROW, 0, DEFAULT) == DEFAULT.engine_allowlist
    assert row_allowlist(LAYOUT_ONE_ROW, 0, DEFAULT) == DEFAULT.engine_allowlist
    assert "X" in row_allowlist(LAYOUT_TWO_ROW, 0, DEFAULT)


def test_number_row_drops_letters_the_ocr_returned():
    cfg = RecognizerConfig(variants=("plain",))
    ocr = FakeOCR([[box("59X1", 0.9)], [box("12B45", 0.9)]])
    raw = read_plate(make_plate(two_row_gray(), LAYOUT_TWO_ROW), ocr, cfg)
    assert raw.rows == ["59X1", "1245"]


# ---------------------------------------------------------------- structure + scoring
@pytest.mark.parametrize("rows,layout,expected", [
    (["59X1", "12345"], LAYOUT_TWO_ROW, True),
    (["59-X1", "123.45"], LAYOUT_TWO_ROW, True),
    (["51F", "12345"], LAYOUT_TWO_ROW, True),
    (["5L56", "12345"], LAYOUT_TWO_ROW, False),       # letter inside the province code
    (["59X1", "12B45"], LAYOUT_TWO_ROW, False),       # letter in the number
    (["59X1", ""], LAYOUT_TWO_ROW, False),
    (["5951", "12345"], LAYOUT_TWO_ROW, False),       # no series letter
    (["59X1"], LAYOUT_TWO_ROW, False),                # wrong number of rows
    (["30A12345"], LAYOUT_ONE_ROW, True),
    (["30A-123.45"], LAYOUT_ONE_ROW, True),
    (["51LD12345"], LAYOUT_ONE_ROW, True),
    (["A3012345"], LAYOUT_ONE_ROW, False),
])
def test_structure_ok(rows, layout, expected):
    assert structure_ok(rows, layout, DEFAULT) is expected


def test_candidate_score_formula():
    c = Candidate("plain", ["x"], [0.8, 0.6], penalty=2, structure=True)
    expected = 0.35 * 2 - 0.7 - 0.2
    assert candidate_score(c, DEFAULT) == pytest.approx(expected)
    assert candidate_score(Candidate("p", ["x"], [0.5], 0), DEFAULT) == pytest.approx(-0.5)


def test_structure_bonus_breaks_a_confidence_tie_in_favour_of_plate_like_rows():
    plain = Candidate("plain", ["5L56", "6046"], [0.5, 0.5], penalty=0, structure=False)
    clean = Candidate("clean", ["59X1", "6046"], [0.45, 0.45], penalty=0, structure=True)
    assert select_candidate([plain, clean], DEFAULT).variant == "clean"


def test_penalty_weight_trades_length_against_confidence():
    long_conf = Candidate("a", ["x"], [0.9], penalty=1)     # 0.35 - 0.9 = -0.55
    fits = Candidate("b", ["y"], [0.3], penalty=0)          # -0.3
    assert select_candidate([long_conf, fits], DEFAULT).variant == "a"
    strict = RecognizerConfig(penalty_weight=2.0)
    assert select_candidate([long_conf, fits], strict).variant == "b"


def test_read_plate_scores_structure_in_the_real_flow():
    cfg = RecognizerConfig(variants=("plain", "clean"))
    ocr = FakeOCR([
        [box("5L56", 0.60)], [box("6046", 0.60)],      # plain: right length, not plate-like
        [box("59X1", 0.55)], [box("6046", 0.55)],      # clean: plate-like, slightly less sure
    ])
    raw = read_plate(make_plate(two_row_gray(), LAYOUT_TWO_ROW), ocr, cfg)
    assert raw.rows == ["59X1", "6046"]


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


# ================================================================ round 2: border crop, filters, retry
# ---------------------------------------------------------------- new defaults
def test_round2_defaults():
    assert DEFAULT.side_crop_frac == 0.045
    assert DEFAULT.readtext_params == {"text_threshold": 0.5, "low_text": 0.3,
                                       "width_ths": 0.35, "add_margin": 0.05}
    assert DEFAULT.readtext_retry_params == {"text_threshold": 0.35, "low_text": 0.2}
    assert DEFAULT.frag_min_height_ratio == 0.45 and DEFAULT.frag_min_area_ratio == 0.015
    assert DEFAULT.frag_edge_min_aspect == 0.22 and DEFAULT.frag_edge_center_frac == 0.06
    assert DEFAULT.frame_max_removed_frac == 0.20


# ---------------------------------------------------------------- side crop
def test_crop_side_margins_cuts_both_sides():
    g = np.zeros((50, 200), dtype=np.uint8)
    assert crop_side_margins(g, 0.045).shape == (50, 182)       # round(9.0) px per side
    assert crop_side_margins(g, 0.0) is g
    assert crop_side_margins(np.zeros((5, 3), dtype=np.uint8), 0.45).shape == (5, 3)  # too narrow: skipped


def test_crop_side_margins_rejects_bad_fraction():
    with pytest.raises(ValueError):
        crop_side_margins(np.zeros((10, 10), dtype=np.uint8), 0.5)


def test_read_variant_crops_the_side_margins_before_ocr():
    ocr = FakeOCR([[]])
    read_variant(white(112, 520), LAYOUT_ONE_ROW, "plain", ocr, DEFAULT)
    cropped_w = 520 - 2 * round(0.045 * 520)                    # 474
    expected = round(cropped_w * DEFAULT.row_height / 112) + 2 * DEFAULT.border_pad
    assert ocr.calls[0][0].shape[1] == expected


# ---------------------------------------------------------------- fragment filter: centre rule + area
# prepared row of 96 x 324 px: area 31104 -> area floor 0.015 * 31104 = 467 px^2
GEOM2 = FragmentFilter(ref_height=72, left=12, right=312,
                       min_height_ratio=0.45, edge_min_aspect=0.22,
                       min_area_ratio=0.015, ref_area=96 * 324,
                       edge_center_frac=0.06, image_width=324)


@pytest.mark.parametrize("bbox,keep", [
    (bb(100, 10, 40, 50), True),       # normal character
    (bb(100, 10, 40, 32), False),      # 32 < 0.45 * 72 = 32.4
    (bb(100, 10, 40, 33), True),       # just above the height limit
    (bb(150, 8, 12, 56), True),        # thin (w/h = 0.21) in the middle: a real '1'
    (bb(150, 8, 8, 56), False),        # same shape but area 448 < 467: tiny junk
    (bb(40, 8, 12, 56), True),         # thin, centre at 14%: inside, kept
    (bb(2, 8, 12, 56), False),         # thin, centre at 2%: outer border
    (bb(310, 8, 12, 56), False),       # thin, centre at 98%: outer border
    (bb(2, 8, 40, 56), True),          # at the edge but wide: a real character
])
def test_fragment_filter_centre_rule_and_area(bbox, keep):
    assert GEOM2.keeps(bbox) is keep


def test_readtext_row_keeps_a_thin_one_and_drops_the_border_piece():
    row = np.full((100, 300), 255, dtype=np.uint8)               # -> prepared 96 x 240
    ocr = FakeOCR([[
        (bb(3, 20, 12, 56), "1", 0.9),                           # outer border, centre 9 px < 6%
        box("5", 0.8, x=60, w=40),
        (bb(120, 20, 12, 56), "1", 0.7),                         # genuine thin '1' in the middle
    ]])
    text, conf = readtext_row(row, ocr, DEFAULT)
    assert text == "51" and conf == pytest.approx(0.75)


def test_readtext_row_passes_round2_tuning():
    ocr = FakeOCR([[box("5", 0.9)]])
    readtext_row(np.full((100, 300), 255, dtype=np.uint8), ocr, DEFAULT)
    kwargs = ocr.calls[0][1]
    assert kwargs["text_threshold"] == 0.5 and kwargs["low_text"] == 0.3
    assert kwargs["width_ths"] == 0.35 and kwargs["add_margin"] == 0.05


# ---------------------------------------------------------------- capped frame removal
def _row_with_stroke(stroke_w):
    row = np.full((60, 200), 255, dtype=np.uint8)
    row[:, 0:stroke_w] = 0            # tall stroke on the left edge = frame
    row[15:45, 50:60] = 0             # two characters
    row[15:45, 90:100] = 0
    return row


def test_remove_frame_cap_leaves_a_stroke_that_is_most_of_the_ink():
    row = _row_with_stroke(6)         # stroke ink 360 of 960: more than 20%
    assert np.array_equal(remove_frame(row, max_removed_frac=0.20), row)
    assert remove_frame(row, max_removed_frac=1.0)[:, :6].min() == 255
    assert remove_frame(row)[:, :6].min() == 255                  # no cap: as before


def test_remove_frame_cap_still_removes_a_small_stroke():
    row = _row_with_stroke(2)         # stroke ink 120 of 720: under 20%
    out = remove_frame(row, max_removed_frac=0.20)
    assert out[:, :2].min() == 255 and out[15:45, 50:60].max() == 0


# ---------------------------------------------------------------- retry of an empty head row
def test_empty_head_row_is_retried_once_with_sensitive_thresholds():
    cfg = RecognizerConfig(variants=("plain",))
    ocr = FakeOCR([[],                                           # row 0, first try: empty
                   [box("59", 0.6, x=60, w=60), box("L1", 0.6, x=140, w=60)],   # row 0, retry
                   [box("21901", 0.9)]])                         # row 1
    raw = read_plate(make_plate(two_row_gray(), LAYOUT_TWO_ROW), ocr, cfg)
    assert raw.rows == ["59L1", "21901"]
    assert [c[1]["text_threshold"] for c in ocr.calls] == [0.5, 0.35, 0.5]
    assert [c[1]["low_text"] for c in ocr.calls] == [0.3, 0.2, 0.3]
    assert ocr.calls[1][1]["width_ths"] == 0.35                  # the retry only overrides what it names


def test_retry_is_limited_to_the_head_row_of_a_two_row_plate():
    cfg = RecognizerConfig(variants=("plain",))
    ocr = FakeOCR([[box("59L1", 0.9)], []])                      # number row empty: no retry
    read_plate(make_plate(two_row_gray(), LAYOUT_TWO_ROW), ocr, cfg)
    assert len(ocr.calls) == 2
    ocr = FakeOCR([[]])                                          # one-row plate empty: no retry
    read_plate(make_plate(white(), LAYOUT_ONE_ROW), ocr, cfg)
    assert len(ocr.calls) == 1


def test_retry_is_not_used_by_the_recognize_engine():
    cfg = RecognizerConfig(engine="recognize", variants=("plain",))
    ocr = FakeOCR([[], []])
    read_plate(make_plate(two_row_gray(), LAYOUT_TWO_ROW), ocr, cfg)
    assert len(ocr.calls) == 2