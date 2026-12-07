"""Select fonts for exported text without mistaking missing-glyph boxes for labels."""

import os
import sys
from pathlib import Path

from fastapi import HTTPException
from PIL import ImageFont


def _system_fonts():
    if sys.platform == "darwin":
        root = Path("/System/Library/Fonts")
        yield from (root / name for name in ("Hiragino Sans GB.ttc", "PingFang.ttc", "Supplemental/Arial Unicode.ttf"))
    elif sys.platform == "win32":
        root = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        yield from (root / name for name in ("msyh.ttc", "msgothic.ttc", "malgun.ttf", "segoeui.ttf"))
    else:
        root = Path("/usr/share/fonts")
        yield from (root / name for name in ("opentype/noto/NotoSansCJK-Regular.ttc", "truetype/wqy/wqy-zenhei.ttc",
                                              "truetype/dejavu/DejaVuSans.ttf"))


def _glyph_signature(font, char):
    mask = font.getmask(char)
    return mask.size, bytes(mask)


class BitmapOverlayFonts:
    """Keep font objects and glyph checks local to one export, not shared across worker threads."""

    def __init__(self):
        self._fonts = [ImageFont.load_default()]
        self._paths = iter(_system_fonts())
        self._coverage = {}

    def for_line(self, line: str):
        if line.isascii():
            return self._fonts[0]
        chars = {char for char in line if not char.isascii() and not char.isspace()}
        for index, font in enumerate(self._fonts):
            if self._supports(index, font, chars):
                return font
        for path in self._paths:
            if not path.is_file():
                continue
            try:
                font = ImageFont.truetype(str(path), size=14)
            except OSError:
                continue
            self._fonts.append(font)
            if self._supports(len(self._fonts) - 1, font, chars):
                return font
        raise HTTPException(422, "No installed export font can render the selected text. Install a suitable system font or deselect that overlay.")

    def _supports(self, index, font, chars):
        # Pillow rasterizes unsupported characters as .notdef, without raising.
        known = self._coverage.setdefault(index, {})
        for char in chars:
            if char not in known:
                if None not in known:
                    known[None] = _glyph_signature(font, chr(0x10ffff))
                known[char] = _glyph_signature(font, char) != known[None]
            if not known[char]:
                return False
        return True
