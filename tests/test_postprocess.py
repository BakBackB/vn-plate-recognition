import math
from dataclasses import replace

import pytest

from vnplate.config import PostprocessConfig, _validate, load_config
from vnplate.postprocess import (REASON_BAD_HEAD, REASON_BAD_NUMBER, REASON_EMPTY,
                                 REASON_UNKNOWN_PROVINCE, correct_head,
                                 correct_number, format_number, head_pattern,
                                 mean_confidence, postprocess, split_head_number,
                                 to_digit, to_letter)
from vnplate.schemas import LAYOUT_ONE_ROW, LAYOUT_TWO_ROW, RawText

CFG = PostprocessConfig(province_codes=frozenset({"29", "30", "51", "59", "62", "77", "86"}))
ONE, TWO = LAYOUT_ONE_ROW, LAYOUT_TWO_ROW


def raw(*rows, conf=0.9):
    return RawText(rows=list(rows), row_conf=[conf] * len(rows))


# ---------------------------------------------------------------- PROJECT_CONTEXT §10 table
@pytest.mark.parametrize("rows,layout,text,valid,reason", [
    (["30A-123.45"], ONE, "30A-123.45", True, ""),                      # clean car plate
    (["59-X1", "123.45"], TWO, "59X1-123.45", True, ""),                # clean motorbike plate
    (["3OA-123.45"], ONE, "30A-123.45", True, ""),                      # O -> 0 in province
    (["59-X1", "12B.45"], TWO, "59X1-128.45", True, ""),                # B -> 8 in number
    (["51F", "123.45"], TWO, "51F-123.45", True, ""),                   # square car plate
    (["30A12345"], ONE, "30A-123.45", True, ""),                        # dash lost
    (["99-X1", "123.45"], TWO, "99X1-123.45", False, REASON_UNKNOWN_PROVINCE),
    (["59-X1", "12.3"], TWO, "59X1-123", False, REASON_BAD_NUMBER),     # number too short
    ([""], ONE, "", False, REASON_EMPTY),                               # empty OCR output
])
def test_table_cases(rows, layout, text, valid, reason):
    res = postprocess(raw(*rows), layout, CFG)
    assert (res.text, res.valid, res.reason) == (text, valid, reason)


def test_valid_result_fields():
    res = postprocess(raw("59-X1", "123.45", conf=0.8), TWO, CFG)
    assert (res.province, res.series, res.number) == ("59", "X1", "123.45")
    assert res.conf == pytest.approx(0.8) and res.reason == ""


# ---------------------------------------------------------------- cases seen in the real Stage 3 output
@pytest.mark.parametrize("rows,layout,text,valid,reason", [
    (["304-18036"], ONE, "30A-180.36", True, ""),                 # A read as 4 at the series position
    (["S9-X1", "123.45"], TWO, "59X1-123.45", True, ""),          # S -> 5 in the province
    (["5912", "16696"], TWO, "5912-166.96", False, REASON_BAD_HEAD),   # series letter read as 1
    (["29D05685"], ONE, "29D-056.85", True, ""),                  # dash lost, number starts with 0
    (["51F-22029"], ONE, "51F-220.29", True, ""),
    (["30a-123.45"], ONE, "30A-123.45", True, ""),                # lower case input
    (["59-X1", "1234"], TWO, "59X1-1234", True, ""),              # 4-digit number: no dot
    (["59-XL", "6003121"], TWO, "59XL-6003121", False, REASON_BAD_NUMBER),   # extra digits
])
def test_real_output_cases(rows, layout, text, valid, reason):
    res = postprocess(raw(*rows), layout, CFG)
    assert (res.text, res.valid, res.reason) == (text, valid, reason)


def test_series_second_char_is_left_as_read():
    # char 3 may be a letter or a digit: 59X1 and 59XB are both fine, neither is "repaired"
    assert postprocess(raw("59-X1", "123.45"), TWO, CFG).series == "X1"
    assert postprocess(raw("59-XB", "20430"), TWO, CFG).series == "XB"


# ---------------------------------------------------------------- guards: never raise on bad OCR
@pytest.mark.parametrize("rows,layout", [
    ([], ONE), ([""], TWO), (["", ""], TWO), (["5"], TWO), (["5", "1"], TWO),
    (["-"], ONE), (["---", "..."], TWO), (["59"], ONE), (["??-??"], ONE),
])
def test_short_or_garbage_text_is_invalid_without_raising(rows, layout):
    res = postprocess(RawText(rows=rows, row_conf=[0.5] * len(rows)), layout, CFG)
    assert res.valid is False and res.reason != ""


def test_no_rows_gives_empty_text_and_zero_confidence():
    res = postprocess(RawText(rows=[], row_conf=[]), ONE, CFG)
    assert res.text == "" and res.reason == REASON_EMPTY and res.conf == 0.0


def test_two_row_layout_with_a_single_row_falls_back_to_one_row_logic():
    assert postprocess(raw("30A-123.45"), TWO, CFG).text == "30A-123.45"


def test_input_is_not_modified():
    r = raw("3OA-123.45")
    postprocess(r, ONE, CFG)
    assert r.rows == ["3OA-123.45"]


# ---------------------------------------------------------------- helpers
def test_to_digit_and_to_letter():
    assert [to_digit(c) for c in "OQDILZSGB"] == list("000112568")
    assert (to_digit("O"), to_digit("S"), to_digit("B"), to_digit("7"), to_digit("X")) == ("0", "5", "8", "7", "X")
    assert (to_letter("0"), to_letter("4"), to_letter("8"), to_letter("A"), to_letter("1")) == ("D", "A", "B", "A", "1")


@pytest.mark.parametrize("head,expected", [
    ("3OA", "30A"), ("S9X1", "59X1"), ("304", "30A"), ("59X1", "59X1"), ("5", "5"), ("", ""),
    ("59", "59"), ("59X0", "59X0"),            # char 3 is untouched
])
def test_correct_head(head, expected):
    assert correct_head(head) == expected


def test_correct_number_maps_letters_to_digits():
    assert correct_number("12B45") == "12845" and correct_number("") == ""


@pytest.mark.parametrize("n,expected", [
    ("12345", "123.45"), ("1234", "1234"), ("123", "123"), ("", ""), ("12B45", "12B45")])
def test_format_number(n, expected):
    assert format_number(n) == expected


def test_split_head_number():
    assert split_head_number(raw("59-X1", "123.45"), TWO, CFG) == ("59-X1", "123.45")
    assert split_head_number(raw("30A-123.45"), ONE, CFG) == ("30A", "123.45")
    assert split_head_number(raw("30A12345"), ONE, CFG) == ("30A", "12345")
    assert split_head_number(raw("30A1234"), ONE, CFG) == ("30A", "1234")      # 5-digit try fails, 4 fits
    assert split_head_number(raw("3OA12345"), ONE, CFG) == ("3OA", "12345")    # head is judged after repair
    assert split_head_number(raw("30A"), ONE, CFG) == ("30A", "")              # cannot split
    assert split_head_number(RawText([], []), ONE, CFG) == ("", "")


def test_mean_confidence():
    assert mean_confidence([0.9, 0.7]) == pytest.approx(0.8)
    assert mean_confidence([]) == 0.0
    assert mean_confidence([float("nan")]) == 0.0 and mean_confidence([math.inf]) == 0.0
    assert mean_confidence([1.5]) == 1.0 and mean_confidence([-1.0]) == 0.0


# ---------------------------------------------------------------- config driven rules
def test_rules_come_from_the_config():
    only_ab = replace(CFG, series_letters="AB")
    assert postprocess(raw("30C-123.45"), ONE, only_ab).reason == REASON_BAD_HEAD
    five_only = replace(CFG, number_len=(5, 5))
    assert postprocess(raw("30A-1234"), ONE, five_only).reason == REASON_BAD_NUMBER
    assert postprocess(raw("30A-12345"), ONE, five_only).valid
    assert postprocess(raw("59-X1", "123.45"), TWO, replace(CFG, province_codes=frozenset({"30"}))
                       ).reason == REASON_UNKNOWN_PROVINCE
    with pytest.raises(ValueError):
        head_pattern(replace(CFG, series_letters=""))


def test_postprocess_config_has_number_len_default_and_is_validated():
    cfg = load_config()
    assert cfg.postprocess.number_len == (4, 5)
    for bad in [(5, 4), (0, 5)]:
        with pytest.raises(ValueError):
            _validate(replace(cfg, postprocess=replace(cfg.postprocess, number_len=bad)))