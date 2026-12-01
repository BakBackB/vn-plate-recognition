"""Quality gates: gate 1 (plate region, preprocess) and gate 2 (OCR result, recognizer)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from vnplate.config import (Config, PlateLimits, PreprocessConfig, QualityConfig,
                            RecognizerConfig, load_config)
from vnplate.preprocess import check_plate_quality, plate_blur_score
from vnplate.recognizer import check_ocr_quality, plate_format_ok
from vnplate.schemas import (REASON_BAD_ASPECT, REASON_BAD_FORMAT, REASON_BAD_LENGTH,
                             REASON_BLURRY, REASON_CLIPPED_EDGE, REASON_LOW_CHAR_CONF,
                             REASON_LOW_MEAN_CONF, REASON_TOO_SMALL, QualityResult,
                             RawText)
from vnplate.utils.quality_report import count_reasons, format_reason_stats

QCFG = QualityConfig()
PRE = PreprocessConfig()
RCFG = RecognizerConfig()

# ---------------------------------------------------------------- gate 1
NOISE = np.random.RandomState(0).randint(0, 256, (500, 800, 3), dtype=np.uint8)   # sharp texture
BLURRY = cv2.GaussianBlur(NOISE, (0, 0), 8)


def quad(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


BSV_OK = quad(300, 200, 160, 115)        # ratio 1.39
BSD_OK = quad(200, 200, 320, 70)         # ratio 4.57


def rotated(q, degrees):
    c = q.mean(axis=0)
    a = np.deg2rad(degrees)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    return ((q - c) @ r.T + c).astype(np.float32)


def gate1(img, q, hint=None, cfg=QCFG):
    return check_plate_quality(img, q, cfg, PRE, hint)


def test_good_plates_pass_and_report_metrics():
    for q, hint in ((BSV_OK, "two_row"), (BSD_OK, "one_row")):
        res = gate1(NOISE, q, hint)
        assert res.ok and res.reason == ""
        assert set(res.metrics) == {"width", "height", "aspect", "border_distance", "blur_score"}
        assert res.metrics["blur_score"] > QCFG.min_blur_score


def test_rotated_plate_is_measured_by_its_own_size():
    res = gate1(NOISE, rotated(BSD_OK, 15), "one_row")
    assert res.ok
    assert res.metrics["width"] == pytest.approx(320, abs=1) and res.metrics["height"] == pytest.approx(70, abs=1)


@pytest.mark.parametrize("q,hint", [
    (quad(300, 200, 80, 20), "one_row"),       # BSD 80x20: too narrow and too short
    (quad(300, 200, 90, 40), "one_row"),       # BSD narrower than 100
    (quad(300, 200, 400, 23), "one_row"),      # BSD shorter than 24
    (quad(300, 200, 60, 30), "two_row"),       # BSV shorter than 38
    (quad(300, 200, 40, 50), "two_row"),       # BSV narrower than 50
])
def test_too_small(q, hint):
    assert gate1(NOISE, q, hint).reason == REASON_TOO_SMALL


def test_size_limits_are_per_layout():
    q = quad(300, 200, 110, 30)                # 110x30: fine for BSD, too short for BSV
    assert gate1(NOISE, q, "one_row", ) .reason in ("", REASON_BAD_ASPECT)   # not too_small
    assert gate1(NOISE, q, "two_row").reason == REASON_TOO_SMALL


@pytest.mark.parametrize("q", [
    quad(2, 200, 160, 115),                    # left corner 2 px from the border
    quad(300, 2, 160, 115),                    # top
    quad(638, 200, 160, 115),                  # right: x max 798 > 799 - 4
    quad(300, 385, 160, 113),                  # bottom: y max 498 > 499 - 4
    quad(-5, 200, 160, 115),                   # sticks out of the image
])
def test_clipped_edge(q):
    res = gate1(NOISE, q, "two_row")
    assert res.reason == REASON_CLIPPED_EDGE


def test_edge_margin_is_configurable():
    q = quad(10, 200, 160, 115)
    assert gate1(NOISE, q, "two_row").ok
    strict = QualityConfig(edge_margin_px=20)
    assert gate1(NOISE, q, "two_row", strict).reason == REASON_CLIPPED_EDGE


def test_bad_aspect_ratio_follows_the_detector_hint():
    assert gate1(NOISE, BSV_OK, "one_row").reason == REASON_BAD_ASPECT     # 1.39 is not a BSD
    assert gate1(NOISE, BSD_OK, "two_row").reason == REASON_BAD_ASPECT     # 4.57 is not a BSV


def test_without_a_hint_the_ratio_rule_picks_the_limits():
    assert gate1(NOISE, BSD_OK, None).ok
    assert gate1(NOISE, BSV_OK, None).ok


def test_blurry():
    res = gate1(BLURRY, BSV_OK, "two_row")
    assert res.reason == REASON_BLURRY and res.metrics["blur_score"] < QCFG.min_blur_score
    assert plate_blur_score(NOISE, BSV_OK) > plate_blur_score(BLURRY, BSV_OK)
    assert gate1(BLURRY, BSV_OK, "two_row", QualityConfig(min_blur_score=0.0)).ok


def test_first_failing_check_is_reported():
    assert gate1(BLURRY, quad(2, 200, 40, 20), "two_row").reason == REASON_TOO_SMALL      # small beats clipped+blurry
    assert gate1(BLURRY, quad(2, 200, 160, 115), "two_row").reason == REASON_CLIPPED_EDGE  # clipped beats blurry
    assert gate1(BLURRY, BSD_OK, "two_row").reason == REASON_BAD_ASPECT                    # aspect beats blurry


def test_disabled_gate_accepts_everything():
    assert gate1(BLURRY, quad(2, 2, 10, 10), "one_row", QualityConfig(enabled=False)).ok


def test_gate1_rejects_invalid_image():
    with pytest.raises(ValueError):
        check_plate_quality(np.zeros((0, 0), np.uint8), BSV_OK, QCFG, PRE)
    with pytest.raises(ValueError):
        gate1(NOISE.astype(np.float32), BSV_OK)


def test_custom_limits():
    cfg = QualityConfig(limits={"one_row": PlateLimits(10, 10, 1.0, 9.0),
                                "two_row": PlateLimits(10, 10, 0.5, 9.0)})
    assert gate1(NOISE, quad(300, 200, 60, 30), "two_row", cfg).ok


# ---------------------------------------------------------------- gate 2
def raw(rows, confs=None):
    return RawText(rows=list(rows), row_conf=list(confs if confs is not None else [0.8] * len(rows)))


def gate2(rows, layout="two_row", confs=None, qcfg=QCFG):
    return check_ocr_quality(raw(rows, confs), layout, RCFG, qcfg)


@pytest.mark.parametrize("rows,layout", [
    (["59X1", "12345"], "two_row"),
    (["59-X1", "123.45"], "two_row"),
    (["51F", "12345"], "two_row"),
    (["51F", "1234"], "two_row"),
    (["30A12345"], "one_row"),
    (["30A-123.45"], "one_row"),
    (["30A1234"], "one_row"),          # 7 characters
    (["30AB12345"], "one_row"),        # 9 characters
])
def test_gate2_accepts_valid_plates(rows, layout):
    res = gate2(rows, layout)
    assert res.ok and res.reason == ""
    assert 7 <= res.metrics["chars"] <= 9


@pytest.mark.parametrize("rows,layout", [
    (["59X1", "123"], "two_row"),              # number too short
    (["59X1", "123456"], "two_row"),           # number too long
    (["59", "12345"], "two_row"),              # head too short
    (["", ""], "two_row"),                     # nothing read
    (["59X112345"], "two_row"),                # wrong number of rows for the layout
    (["30A12"], "one_row"),                    # 5 characters
    (["30AB123456"], "one_row"),               # 10 characters
    ([""], "one_row"),
])
def test_gate2_bad_length(rows, layout):
    assert gate2(rows, layout).reason == REASON_BAD_LENGTH


@pytest.mark.parametrize("rows,layout", [
    (["5L56", "12345"], "two_row"),            # letter in the province code
    (["59X1", "12B45"], "two_row"),            # letter in the number
    (["5951", "12345"], "two_row"),            # no series letter
    (["A3012345"], "one_row"),
    (["30A123B5"], "one_row"),
])
def test_gate2_bad_format_and_the_switch(rows, layout):
    assert gate2(rows, layout).reason == REASON_BAD_FORMAT
    relaxed = QualityConfig(check_format=False)
    assert gate2(rows, layout, qcfg=relaxed).ok          # Stage 4 may still repair it


def test_gate2_confidence_checks():
    assert gate2(["59X1", "12345"], confs=[0.3, 0.3]).reason == REASON_LOW_MEAN_CONF
    assert gate2(["59X1", "12345"], confs=[0.9, 0.2]).reason == REASON_LOW_CHAR_CONF   # mean .55 is fine
    assert gate2(["59X1", "12345"], confs=[0.4, 0.4]).ok
    assert gate2(["59X1", "12345"], confs=[0.1, 0.1], qcfg=QualityConfig(min_mean_conf=0, min_char_conf=0)).ok


def test_gate2_first_failing_check_wins():
    assert gate2(["5L5", "123"], confs=[0.0, 0.0]).reason == REASON_BAD_LENGTH
    assert gate2(["5L56", "12345"], confs=[0.0, 0.0]).reason == REASON_BAD_FORMAT


def test_gate2_never_modifies_the_text_and_can_be_disabled():
    r = raw(["5L56", "12"])
    res = check_ocr_quality(r, "two_row", RCFG, QualityConfig(enabled=False))
    assert res.ok and r.rows == ["5L56", "12"]


def test_gate2_empty_confidence_list_is_safe():
    res = check_ocr_quality(RawText(rows=[], row_conf=[]), "two_row", RCFG, QCFG)
    assert res.reason == REASON_BAD_LENGTH


@pytest.mark.parametrize("rows,expected", [
    (["59X1", "12345"], True), (["30A", "1234"], True), (["59X1", "1234"], True),
    (["59XX", "12345"], True), (["30A-123.45"], True), (["5X", "12345"], False),
    (["59X1", "123"], False), (["59X1", "123456"], False), ([""], False),
])
def test_plate_format_ok(rows, expected):
    assert plate_format_ok(rows, RCFG) is expected


# ---------------------------------------------------------------- config
def test_quality_defaults_and_yaml():
    cfg = load_config()
    q = cfg.quality
    assert q.enabled and q.min_blur_score == 65.0 and q.edge_margin_px == 4
    assert (q.min_mean_conf, q.min_char_conf) == (0.40, 0.25) and q.check_format
    assert q.limits["one_row"] == PlateLimits(100, 24, 3.0, 6.5)      # BSD
    assert q.limits["two_row"] == PlateLimits(50, 38, 1.0, 2.2)       # BSV


def test_old_positional_config_construction_still_works():
    cfg = load_config()
    old = Config(cfg.detector, cfg.preprocess, cfg.recognizer, cfg.postprocess, cfg.root)
    assert old.quality == QualityConfig()


def _write_cfg(tmp_path, old, new):
    text = (Path(__file__).resolve().parents[1] / "configs" / "config.yaml").read_text()
    assert old in text
    p = tmp_path / "c.yaml"
    p.write_text(text.replace(old, new))
    return p


@pytest.mark.parametrize("old,new", [
    ("BSV: {min_width: 50,  min_height: 38, aspect_ratio: [1.0, 2.2]}", "XYZ: {min_width: 50}"),
    ("aspect_ratio: [1.0, 2.2]", "aspect_ratio: [3.0, 2.2]"),
    ("min_blur_score: 65.0", "min_blur_score: -1"),
    ("min_mean_conf: 0.40", "min_mean_conf: 1.5"),
    ("min_char_conf: 0.25", "min_char_conf: -0.1"),
    ("edge_margin_px: 4", "edge_margin_px: -2"),
])
def test_quality_config_rejects_bad_values(tmp_path, old, new):
    with pytest.raises(ValueError):
        load_config(_write_cfg(tmp_path, old, new))


def test_quality_yaml_overrides(tmp_path):
    cfg = load_config(_write_cfg(tmp_path, "BSD: {min_width: 100, min_height: 24,",
                                 "BSD: {min_width: 80, min_height: 20,"))
    assert cfg.quality.limits["one_row"].min_width == 80
    assert cfg.quality.limits["one_row"].min_height == 20
    assert cfg.quality.limits["two_row"].min_height == 38


# ---------------------------------------------------------------- reporting
def test_reason_stats_format():
    reasons = count_reasons(["blurry", "", None, "too_small", "blurry", "bad_length"])
    assert reasons == {"blurry": 2, "too_small": 1, "bad_length": 1}
    text = format_reason_stats(10, reasons)
    assert text.splitlines()[0] == "plates: total 10 | kept 6 | rejected 4"
    assert text.splitlines()[1].split() == ["blurry", "2"]
    assert format_reason_stats(3, {}).splitlines() == ["plates: total 3 | kept 3 | rejected 0"]


def test_quality_result_defaults_are_backward_compatible():
    r = QualityResult(True)
    assert r.reason == "" and r.metrics == {}