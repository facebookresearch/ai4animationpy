# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from pathlib import Path

import pyray as pr

RAYLIB_FONT = "Raylib"
DEFAULT_FONT = "Inter"
FONT_SIZE = 64
FONT_FILES = {
    "Inter": "Inter-Regular.ttf",
    "Lato": "Lato-Regular.ttf",
    "Montserrat": "Montserrat-Regular.ttf",
    "Roboto": "Roboto-Regular.ttf",
    "JetBrains Mono": "JetBrainsMono-Regular.ttf",
}

_Fonts = {}
_Selected = DEFAULT_FONT


def Names():
    return (*FONT_FILES, RAYLIB_FONT)


def Selected():
    return _Selected


def Load():
    if _Fonts:
        return

    resources = Path(__file__).parent / "resources" / "fonts"
    for name, filename in FONT_FILES.items():
        font = pr.load_font_ex(str(resources / filename), FONT_SIZE, None, 0)
        if font.texture.id == 0:
            Unload()
            raise RuntimeError(f"Failed to load font: {resources / filename}")
        pr.set_texture_filter(font.texture, pr.TEXTURE_FILTER_BILINEAR)
        _Fonts[name] = font


def Unload():
    for font in _Fonts.values():
        pr.unload_font(font)
    _Fonts.clear()


def Select(name):
    global _Selected

    if name not in Names():
        raise ValueError(f"Unknown font: {name}")
    _Selected = name


def Measure(text, size):
    text = "None" if text is None else text
    if _Selected == RAYLIB_FONT:
        return pr.Vector2(float(pr.measure_text(text, int(size))), float(size))
    return pr.measure_text_ex(_Fonts[_Selected], text, float(size), 0.0)


def Draw(text, x, y, size, color):
    text = "None" if text is None else text
    if _Selected == RAYLIB_FONT:
        pr.draw_text(text, int(x), int(y), int(size), color)
        return
    pr.draw_text_ex(
        _Fonts[_Selected],
        text,
        pr.Vector2(float(x), float(y)),
        float(size),
        0.0,
        color,
    )
