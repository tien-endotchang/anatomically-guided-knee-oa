"""Vector drawing primitives in top-left, point coordinates."""

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from kneeoa.methods.ours.p0 import sha


def font_files(config=None):
    base = Path(matplotlib.get_data_path()) / "fonts/ttf"
    fonts = {
        k: (base / f"{v}.ttf", 0)
        for k, v in {
            "sans": "DejaVuSans",
            "sb": "DejaVuSans-Bold",
            "serif": "DejaVuSerif",
            "overview_r": "DejaVuSerif",
            "overview_b": "DejaVuSerif-Bold",
            "overview_i": "DejaVuSerif-Italic",
            "bold": "DejaVuSerif-Bold",
            "matrix": "DejaVuSans",
            "italic": "DejaVuSans-Oblique",
        }.items()
    }
    if config:
        for name, (path, index) in json.loads(config.read_text()).items():
            if name not in fonts:
                raise ValueError(f"Unknown font role {name}")
            fonts[name] = (config.parent / path, index)
    return fonts


def register(config=None):
    fonts = font_files(config)
    for name, (path, index) in fonts.items():
        fm.registerFont(TTFont(name, str(path), subfontIndex=index))
    return {name: [sha(p), index] for name, (p, index) in fonts.items()}


K = "#000000"
G = "#434a50"
W = "#ffffff"
GREEN = "#c5e0b4"
BLUE = "#bdd7ee"
YELLOW = "#ffe699"
PEACH = "#f8cbad"
ORANGE = "#f4b183"
TEAL = "#084f6a"
RED = "#c00000"


def rgb(s):
    return HexColor(s) if type(s) == str else s


def tint(bg, z):
    return np.rint(
        bg[:, :, None].astype("f") * (1 - z[:, :, None])
        + z[:, :, None] * np.array([220, 18, 8], "f")
    ).astype("uint8")


class Drawing:
    def __init__(self, destination):
        self.destination = destination

    def begin(self, n, h, w=512):
        rl_config.useA85 = 0
        self.height = h
        self.canvas = Canvas(
            str(self.destination / f"Figure_{n}.pdf"),
            pagesize=(w, h),
            invariant=True,
            pageCompression=1,
        )
        self.canvas.setAuthor("Study team")
        self.canvas.setTitle("Figure " + str(n))
        self.canvas.setLineJoin(1)
        self.canvas.setLineCap(1)

    def end(self):
        self.canvas.showPage()
        self.canvas.save()

    def t(self, x, y, s, size=8, font="sans", align="c", col=K, lim=None):
        s = str(s)
        width = fm.stringWidth(s, font, size)
        if lim and width > lim + 0.05:
            # Free replacement fonts occasionally have wider glyphs.
            size *= lim / width
            if size < 5:
                raise ValueError("Label too wide")
        self.canvas.setFont(font, size)
        self.canvas.setFillColor(rgb(col))
        {
            "l": self.canvas.drawString,
            "r": self.canvas.drawRightString,
            "c": self.canvas.drawCentredString,
        }[align](x, self.height - y - size * 0.335, s)

    def box(self, x, y, w, h, fill=None, st=None, lw=0.7):
        if fill:
            self.canvas.setFillColor(rgb(fill))
        if st:
            self.canvas.setStrokeColor(rgb(st))
            self.canvas.setLineWidth(lw)
        self.canvas.rect(
            x, self.height - y - h, w, h, fill=int(bool(fill)), stroke=int(bool(st))
        )

    def path(self, pts, color=K, lw=0.8, dash=(), arrow=False):
        self.canvas.saveState()
        self.canvas.setLineWidth(lw)
        self.canvas.setStrokeColor(rgb(color))
        self.canvas.setFillColor(rgb(color))
        if dash:
            self.canvas.setDash(*dash)
        p = self.canvas.beginPath()
        p.moveTo(pts[0][0], self.height - pts[0][1])
        for x, y in pts[1:]:
            p.lineTo(x, self.height - y)
        self.canvas.drawPath(p)
        self.canvas.setDash()
        if arrow:
            x, y = pts[-1]
            ang = math.atan2(y - pts[-2][1], x - pts[-2][0])
            p = self.canvas.beginPath()
            p.moveTo(x, self.height - y)
            for off in (0.43, -0.43):
                p.lineTo(
                    x - 5 * math.cos(ang + off),
                    self.height - y + 5 * math.sin(ang + off),
                )
            p.close()
            self.canvas.drawPath(p, fill=1, stroke=0)
        self.canvas.restoreState()

    def arr(self, x, y, r):
        self.path([(x, y), (r, y)], arrow=True, lw=1)

    def dot(self, x, y, r, col=K, stroke=None, lw=0.4):
        self.canvas.setFillColor(rgb(col))
        if stroke:
            self.canvas.setStrokeColor(rgb(stroke))
            self.canvas.setLineWidth(lw)
        self.canvas.circle(x, self.height - y, r, stroke=int(bool(stroke)), fill=1)

    def img(self, ar, x, y, w, h=None):
        # Arrays are the native study panels, with no raster warping.
        if h is None:
            h = w * ar.shape[0] / ar.shape[1]
        self.canvas.drawImage(
            ImageReader(Image.fromarray(ar)), x, self.height - y - h, w, h, mask="auto"
        )
        return h

    def tag(self, x, y, s, fs=8.5):
        tw = fm.stringWidth(str(s), "sb", fs)
        self.box(x - tw / 2 - 2.5, y - fs * 0.72, tw + 5, fs * 1.48, K)
        self.t(x, y, s, fs, "sb", "c", W)

    def annot(self, x, y, title):
        self.t(x, y, title, 11, "bold", "l")

    def block(self, x, y, w, h, col, r=6, sw=0.9):
        self.canvas.setLineWidth(sw)
        self.canvas.setFillColor(rgb(col))
        self.canvas.setStrokeColor(rgb(K))
        self.canvas.roundRect(x, self.height - y - h, w, h, r, fill=1, stroke=1)

    def bins(self, x, y, n, w, h, col):
        self.box(x, y, w, h, col, K, 0.48)
        for j in range(1, n):
            self.path([(x + w * j / n, y), (x + w * j / n, y + h)], K, 0.48)
