"""Overlay labels that may be CJK: cv2's Hershey fonts draw only ASCII (CJK became ??? on frames)."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# The first readable CJK-capable font wins (Windows, Debian/Ubuntu Noto CJK, macOS).
FONTS = ('C:/Windows/Fonts/msjh.ttc', 'C:/Windows/Fonts/NotoSansTC-VF.ttf',
         '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
         '/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc', '/System/Library/Fonts/PingFang.ttc')


@lru_cache(maxsize=4)
def _font(size: int):
    for path in FONTS:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return None


def put_text(canvas, text: str, origin: tuple[int, int], color, scale: float = .5):
    """cv2.putText for ASCII; other text is drawn with a CJK font, its baseline at `origin` as cv2 does."""
    font = None if text.isascii() else _font(max(10, round(scale * 32)))
    if font is None:
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        return
    ascent, descent = font.getmetrics()
    width = round(font.getlength(text)) + 2
    x, y = origin
    left, top = max(0, x), max(0, y - ascent)
    right, bottom = min(canvas.shape[1], x + width), min(canvas.shape[0], y + descent)
    if right <= left or bottom <= top:
        return
    # Draw on just the label's patch (BGR <-> RGB) to keep each frame cheap.
    patch = Image.fromarray(np.ascontiguousarray(canvas[top:bottom, left:right, ::-1]))
    ImageDraw.Draw(patch).text((x - left, y - ascent - top), text, font=font,
                               fill=tuple(int(value) for value in color[::-1]))
    canvas[top:bottom, left:right] = np.asarray(patch)[:, :, ::-1]
