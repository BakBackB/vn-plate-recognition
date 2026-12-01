import numpy as np
import pytest

from vnplate.preprocess import ensure_dark_on_light


def light_plate_with_black_border():
    """Light plate, dark text, thick black border: dark pixels dominate overall."""
    img = np.zeros((100, 200), dtype=np.uint8)            # black border
    img[15:85, 30:170] = 200                              # light plate core
    img[40:60, 60:140] = 30                               # dark text
    return img


def test_core_rule_ignores_a_thick_black_border():
    img = light_plate_with_black_border()
    # whole image: bright share < 0.5 -> the old rule would invert it (wrongly)
    assert np.count_nonzero(img > 100) / img.size < 0.5
    assert np.array_equal(ensure_dark_on_light(img), img)            # default margin 0.15
    assert not np.array_equal(ensure_dark_on_light(img, margin=0.0), img)


def test_white_text_on_dark_plate_is_inverted():
    img = np.full((100, 200), 40, dtype=np.uint8)
    img[40:60, 60:140] = 230
    out = ensure_dark_on_light(img)
    assert out[50, 100] < out[5, 5]                         # text now darker than background
    assert img[50, 100] == 230                              # input untouched


def test_dark_text_on_light_plate_is_unchanged():
    img = np.full((100, 200), 220, dtype=np.uint8)
    img[40:60, 60:140] = 20
    assert np.array_equal(ensure_dark_on_light(img), img)


def test_constant_core_and_tiny_images_are_safe():
    flat = np.full((100, 200), 128, dtype=np.uint8)
    assert ensure_dark_on_light(flat) is flat
    tiny = np.array([[10, 240], [240, 10]], dtype=np.uint8)
    ensure_dark_on_light(tiny)                              # empty core falls back, no crash


def test_invalid_margin_and_input():
    img = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(ValueError):
        ensure_dark_on_light(img, margin=0.5)
    with pytest.raises(ValueError):
        ensure_dark_on_light(img.astype(np.float32))
