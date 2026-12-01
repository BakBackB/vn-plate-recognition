from dataclasses import replace
from itertools import cycle

import cv2
import numpy as np
import pytest

import vnplate.pipeline as pl
from vnplate.config import QualityConfig, load_config
from vnplate.schemas import Detection, Models

BASE = load_config()
CFG_OFF = replace(BASE, quality=QualityConfig(enabled=False))       # gates off
CFG_ON = replace(BASE, quality=QualityConfig(check_format=False))   # gates on, Stage 4 repairs format
ONE_ROW_QUAD = [[40, 60], [440, 60], [440, 150], [40, 150]]           # 400 x 90, aspect 4.4
TWO_ROW_QUAD = [[40, 20], [240, 20], [240, 160], [40, 160]]           # 200 x 140, aspect 1.4


def box(text, conf=0.9):
    return ([[60, 10], [160, 10], [160, 60], [60, 60]], text, conf)


class FakeOCR:
    """Returns the scripted fragments in turn (cycling), whatever image it gets."""

    def __init__(self, *outputs):
        self.outputs = cycle(outputs)
        self.calls = 0

    def readtext(self, image, **kwargs):
        self.calls += 1
        return next(self.outputs)

    recognize = readtext


def photo(h=240, w=520):
    rng = np.random.RandomState(0)
    return rng.randint(0, 255, (h, w, 3)).astype(np.uint8)       # sharp noise: passes the blur gate


def models(ocr):
    return Models(detector=object(), ocr=ocr)


def detections(monkeypatch, *dets):
    monkeypatch.setattr(pl, "detect_plates", lambda image, model, cfg: list(dets))


# ---------------------------------------------------------------- happy path
def test_one_row_plate_is_read_end_to_end(monkeypatch):
    detections(monkeypatch, Detection(ONE_ROW_QUAD, 0.9, "one_row"))
    ocr = FakeOCR([box("30A12345")])
    res = pl.recognize(photo(), models(ocr), CFG_OFF)
    assert len(res) == 1
    r = res[0]
    assert r.valid and r.text == "30A-123.45" and r.reason == ""
    assert (r.province, r.series, r.number) == ("30", "A", "123.45")
    assert r.det_conf == 0.9 and r.score == pytest.approx(0.9 * r.conf)
    assert r.corners.shape == (4, 2)


def test_two_row_plate_reads_head_then_number(monkeypatch):
    detections(monkeypatch, Detection(TWO_ROW_QUAD, 0.8, "two_row"))
    ocr = FakeOCR([box("59X1")], [box("12345")])                 # head row, number row, ...
    r = pl.recognize(photo(), models(ocr), CFG_OFF)[0]
    assert r.valid and r.text == "59X1-123.45"
    assert ocr.calls >= 2


def test_results_keep_detector_order_and_one_per_detection(monkeypatch):
    detections(monkeypatch, Detection(ONE_ROW_QUAD, 0.9, "one_row"),
               Detection(ONE_ROW_QUAD, 0.5, "one_row"))
    res = pl.recognize(photo(), models(FakeOCR([box("30A12345")])), CFG_OFF)
    assert [r.det_conf for r in res] == [0.9, 0.5]


def test_no_detection_gives_empty_list(monkeypatch):
    detections(monkeypatch)
    ocr = FakeOCR([])
    assert pl.recognize(photo(), models(ocr), CFG_ON) == [] and ocr.calls == 0


# ---------------------------------------------------------------- stage 4 verdicts pass through
def test_grammar_failure_is_reported_by_stage_4(monkeypatch):
    detections(monkeypatch, Detection(ONE_ROW_QUAD, 0.9, "one_row"))
    r = pl.recognize(photo(), models(FakeOCR([box("01A12345")])), CFG_OFF)[0]
    assert not r.valid and r.reason == "unknown_province" and r.text == "01A-123.45"


def test_character_repair_happens_in_the_pipeline(monkeypatch):
    detections(monkeypatch, Detection(ONE_ROW_QUAD, 0.9, "one_row"))
    r = pl.recognize(photo(), models(FakeOCR([box("30A1234S")])), CFG_OFF)[0]
    assert r.valid and r.text == "30A-123.45"


# ---------------------------------------------------------------- gates
def test_gate_1_rejects_without_reading(monkeypatch):
    tiny = [[10, 10], [40, 10], [40, 20], [10, 20]]               # 30 x 10 px
    detections(monkeypatch, Detection(tiny, 0.9, "one_row"))
    ocr = FakeOCR([box("30A12345")])
    r = pl.recognize(photo(), models(ocr), CFG_ON)[0]
    assert not r.valid and r.reason == "too_small" and r.text == ""
    assert ocr.calls == 0 and r.det_conf == 0.9 and r.score == 0.0 and r.corners is not None


def test_gate_2_rejects_a_bad_reading_but_keeps_the_text(monkeypatch):
    detections(monkeypatch, Detection(ONE_ROW_QUAD, 0.9, "one_row"))
    r = pl.recognize(photo(), models(FakeOCR([box("30A12", 0.9)])), CFG_ON)[0]
    assert not r.valid and r.reason == "bad_length" and r.text != ""


def test_gate_2_low_confidence(monkeypatch):
    detections(monkeypatch, Detection(ONE_ROW_QUAD, 0.9, "one_row"))
    r = pl.recognize(photo(), models(FakeOCR([box("30A12345", 0.1)])), CFG_ON)[0]
    assert not r.valid and r.reason == "low_mean_conf"


def test_good_plate_passes_both_gates(monkeypatch):
    detections(monkeypatch, Detection(ONE_ROW_QUAD, 0.9, "one_row"))
    r = pl.recognize(photo(), models(FakeOCR([box("30A12345", 0.9)])), CFG_ON)[0]
    assert r.valid and r.text == "30A-123.45"


def test_gates_can_be_turned_off(monkeypatch):
    tiny = [[10, 10], [40, 10], [40, 20], [10, 20]]
    detections(monkeypatch, Detection(tiny, 0.9, "one_row"))
    ocr = FakeOCR([box("30A12345")])
    pl.recognize(photo(), models(ocr), CFG_OFF)
    assert ocr.calls > 0                                          # not rejected by gate 1


def test_degenerate_corners_do_not_stop_the_other_plates(monkeypatch):
    line = [[50, 50], [100, 50], [150, 50], [200, 50]]            # zero area
    detections(monkeypatch, Detection(line, 0.9, "one_row"),
               Detection(ONE_ROW_QUAD, 0.8, "one_row"))
    res = pl.recognize(photo(), models(FakeOCR([box("30A12345")])), CFG_OFF)
    assert res[0].reason == pl.REASON_PREPROCESS_FAILED and not res[0].valid
    assert res[1].valid


# ---------------------------------------------------------------- input checks
@pytest.mark.parametrize("bad", [None, np.zeros((0, 10, 3), np.uint8),
                                 np.zeros((10, 10, 3), np.float32), np.zeros(10, np.uint8)])
def test_invalid_image_raises(bad, monkeypatch):
    detections(monkeypatch)
    with pytest.raises(ValueError):
        pl.recognize(bad, models(FakeOCR([])), CFG_ON)


def test_gray_image_is_accepted(monkeypatch):
    detections(monkeypatch, Detection(ONE_ROW_QUAD, 0.9, "one_row"))
    gray = cv2.cvtColor(photo(), cv2.COLOR_BGR2GRAY)
    assert pl.recognize(gray, models(FakeOCR([box("30A12345")])), CFG_OFF)[0].valid


def test_load_models_builds_both_models(monkeypatch):
    monkeypatch.setattr(pl, "load_detector", lambda cfg: "DET")
    monkeypatch.setattr(pl, "load_recognizer", lambda: "OCR")
    m = pl.load_models(BASE)
    assert (m.detector, m.ocr) == ("DET", "OCR")