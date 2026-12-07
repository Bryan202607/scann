"""Icône de l'application (jambes en brindille sur fond ardoise) : python installer/make_icon.py nexusstep.ico"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

BG, EDGE, STEEL, LIGHT = (22, 26, 32), (66, 75, 88), (96, 165, 224), (190, 220, 245)


def make_icon(path: Path) -> None:
    size, ss = 256, 4
    img = Image.new("RGBA", (size * ss, size * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = lambda v: [int(c * ss) for c in v]
    d.rounded_rectangle(s([8, 8, 248, 248]), 44 * ss, fill=BG, outline=EDGE, width=4 * ss)
    hip, knee_l, ank_l, knee_r, ank_r = (128, 70), (98, 142), (76, 212), (158, 140), (168, 212)
    for a, b in ((hip, knee_l), (knee_l, ank_l), (hip, knee_r), (knee_r, ank_r)):
        d.line(s([*a, *b]), fill=STEEL, width=14 * ss)
    for (x, y), r in ((hip, 17), (knee_l, 15), (ank_l, 15), (knee_r, 15), (ank_r, 15)):
        d.ellipse(s([x - r, y - r, x + r, y + r]), fill=STEEL)
        d.ellipse(s([x - r * 0.6, y - r * 0.6, x - r * 0.1, y - r * 0.1]), fill=LIGHT)
    img = img.resize((size, size), Image.LANCZOS)
    img.save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


if __name__ == "__main__":
    make_icon(Path(sys.argv[1] if len(sys.argv) > 1 else "nexusstep.ico"))
