"""Render the full 74-landmark field of view used in the manuscript."""

from math import hypot
from base64 import b64encode
import xml.etree.ElementTree as ET
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fm
from reportlab import rl_config
from reportlab.lib.colors import HexColor


TILES = (12, 15, 37)  # one-based positions in the 41-patch input


def draw_overview(assets, destination):
    """Emit a PDF and grouped editable SVG from the same vector layout."""
    previous = rl_config.useA85
    try:
        rl_config.useA85 = 1
        _draw(assets, destination)
    finally:
        rl_config.useA85 = previous


def _draw(assets, destination):
    W, H = 1100, 372
    sc = 466 / W
    c = Canvas(
        str(destination), pagesize=(W * sc, H * sc), pageCompression=1, invariant=1
    )
    c.setTitle("Joint grading and predicted-KL attribution")
    c.setAuthor("Hsieh et al.")
    c.scale(sc, sc)
    c.setLineJoin(1)
    c.setLineCap(1)
    family = (
        "Times New Roman, Times, serif"
        if "Times" in str(fm.getFont("overview_r").face.name)
        else "DejaVu Serif, serif"
    )
    ink = "#121212"
    green, blue, yellow = "#C6E0B4", "#BDD7EE", "#FFE699"
    peach, orange, slate = "#F8CBAD", "#F4B183", "#B4C5D9"
    grey, white = "#F2F2F2", "#FFFFFF"
    # Mirror the vector primitives in a self-contained, editable SVG.
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "xmlns:xlink": "http://www.w3.org/1999/xlink",
            "viewBox": f"0 0 {W} {H}",
            "width": str(W),
            "height": str(H),
            "stroke-linejoin": "round",
            "stroke-linecap": "round",
        },
    )
    ET.SubElement(svg, "title").text = "Joint grading and predicted-KL attribution"
    layer = None

    def group(name):
        nonlocal layer
        layer = ET.SubElement(svg, "g", id=name)

    def el(tag, **args):
        return ET.SubElement(
            layer, tag, {k.replace("_", "-"): str(v) for k, v in args.items()}
        )

    def style(fill=white, lw=2.1):
        c.setLineWidth(lw)
        c.setStrokeColor(HexColor(ink))
        c.setFillColor(HexColor(fill))

    def label(x, y, text, size=20, font="r", align="c", limit=None):
        font = "overview_" + font
        w = fm.stringWidth(text, font, size)
        if limit is not None and w > limit:
            size *= limit / w
            w = fm.stringWidth(text, font, size)
        c.setFont(font, size)
        c.setFillColor(HexColor(ink))
        anchor = {"l": "start", "c": "middle", "r": "end"}[align]
        el(
            "text",
            x=x,
            y=y + size * 0.315,
            font_size=size,
            font_family=family,
            font_weight="bold" if font == "overview_b" else "normal",
            font_style="italic" if font == "overview_i" else "normal",
            fill=ink,
            text_anchor=anchor,
        ).text = text
        c.drawString(
            x - ({"l": 0, "c": 0.5, "r": 1}[align]) * w, H - y - size * 0.315, text
        )

    def panel(x, y, w, h, color=white, r=15, lw=2.1):
        style(color, lw)
        el(
            "rect",
            x=x,
            y=y,
            width=w,
            height=h,
            rx=r,
            fill=color,
            stroke=ink,
            stroke_width=lw,
        )
        c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=1)

    def line(points, arrow=False, lw=2.15, dash=False):
        style(ink, lw)
        el(
            "polyline",
            points=" ".join(f"{x},{y}" for x, y in points),
            fill="none",
            stroke=ink,
            stroke_width=lw,
            stroke_dasharray="5 4" if dash else "none",
        )
        if dash:
            c.setDash([5, 4])
        p = c.beginPath()
        p.moveTo(points[0][0], H - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, H - y)
        c.drawPath(p)
        c.setDash([])
        if not arrow:
            return
        a, b = points[-2]
        dx, dy = x - a, y - b
        u, v = dx / hypot(dx, dy), dy / hypot(dx, dy)
        tips = [(x + u, y + v)] + [
            (x - 9 * u + t * v, y - 9 * v - t * u) for t in [-4.7, 4.7]
        ]
        el("polygon", points=" ".join(f"{sx},{sy}" for sx, sy in tips), fill=ink)
        tri = c.beginPath()
        tri.moveTo(x + u, H - y - v)
        for t in [-4.7, 4.7]:
            tri.lineTo(x - 9 * u + t * v, H - y + 9 * v + t * u)
        tri.close()
        c.drawPath(tri, stroke=0, fill=1)

    def go(x1, y1, x2, y2):
        line([(x1, y1), (x2, y2)], True)

    def tile(filename, x, y, w, h):
        href = (
            "data:image/png;base64,"
            + b64encode((assets / filename).read_bytes()).decode()
        )
        el(
            "image",
            x=x,
            y=y,
            width=w,
            height=h,
            preserveAspectRatio="none",
            **{"xlink:href": href},
        )
        c.drawImage(ImageReader(str(assets / filename)), x, H - y - h, w, h)

    def dots(x, y):
        style(ink)
        for i in [-1, 0, 1]:
            el("circle", cx=x, cy=y + i * 6, r=1.75, fill=ink)
            c.circle(x, H - y - i * 6, 1.75, fill=1, stroke=0)

    def cells(cx, y, n, color, w=20, h=16):
        start = cx - n * w / 2
        style(color, 1.4)
        el(
            "rect",
            x=start,
            y=y,
            width=n * w,
            height=h,
            fill=color,
            stroke=ink,
            stroke_width=1.4,
        )
        c.rect(start, H - y - h, n * w, h, fill=1, stroke=1)
        for j in range(1, n):
            el(
                "line",
                x1=start + j * w,
                x2=start + j * w,
                y1=y,
                y2=y + h,
                stroke=ink,
                stroke_width=1.4,
            )
            c.line(start + j * w, H - y, start + j * w, H - y - h)

    def stack(x, source, origin):
        for im, y in zip(TILES, [71, 126, 202], strict=True):
            tile(f"{source}/{im:02d}.png", x, y, 49, 49)
            go(origin, 150, x - 4, y + 24.5)
        dots(x + 24.5, 188)
        line([(x + 55, 72), (x + 63, 72), (x + 63, 250), (x + 55, 250)], lw=2)

    # The source and overlay always share a crop, projection and aspect ratio.
    group("headings")
    label(2, 14, "Model and Workflow", 28, "b", "l")
    label(682, 14, "Visualization", 28, "b", "l")
    group("radiograph")
    size = 186
    width_px, height_px = ImageReader(str(assets / "radiograph_bf74.png")).getSize()
    height = size * height_px / width_px
    top = 80
    label(95, 55, "Knee radiograph", 20)
    tile("radiograph_bf74.png", 2, top, size, height)
    group("localization")
    go(188, 150, 212, 150)
    panel(213, 109, 108, 82, slate, 11)
    for i, t in enumerate(["BoneFinder", "landmark", "detection"]):
        label(267, 128 + 22 * i, t, 18.5, "b" if i == 0 else "r", limit=104)
    group("patches")
    stack(350, "patches", 321)
    label(374.5, 52, "41 patches", 20)
    label(374.5, 267, "16 × 16 pixels", 18)
    go(413, 150, 437, 150)
    group("MIL")
    label(550, 52, "Attention-based MIL", 21, "b")
    # Give the two inner arrows and the two outside margins the same height.
    mil_top, mil_height, block_height = 71, 180, 36
    stages = [
        (green, "Feature extractor"),
        (blue, "Gated attention"),
        (yellow, "Multi-head classifier"),
    ]
    gap = (mil_height - len(stages) * block_height) / (len(stages) + 1)
    panel(438, mil_top, 224, mil_height, grey, 22, 2.3)
    for j, (color, title) in enumerate(stages):
        y = mil_top + gap + j * (block_height + gap)
        panel(451, y, 198, block_height, color, 6)
        label(550, y + block_height / 2, title, 20, "r", limit=193)
        if j:
            go(550, y - gap, 550, y - 1)
    classifier_bottom = mil_top + mil_height - gap
    classifier_mid = classifier_bottom - block_height / 2
    group("HiResCAM")
    line([(649, classifier_mid), (674, classifier_mid), (674, 150), (687, 150)], True)
    label(742, 89, "Predicted", 18.5)
    label(742, 111, "KL logit", 18.5)
    panel(688, 128, 108, 44, orange, 9)
    label(742, 150, "HiResCAM", 19, "b", limit=102)
    group("patch-maps")
    stack(825, "overlays", 796)
    label(849.5, 52, "Patch maps", 20)
    label(849.5, 267, "One fold", 18)
    group("heatmap")
    go(888, 150, 910, 150)
    label(1005, 55, "KL attribution", 20)
    tile("joint_smoothed_bf74.png", 912, top, size, height)
    # Seven grading heads share one horizontal output panel.
    group("heads")
    go(550, classifier_bottom, 550, 285)
    left = 204
    width = W - 2 * left
    panel(left, 286, width, 83, white, 15)
    sep = left + width * 0.235
    line([(sep, 298), (sep, 357)], lw=1.35)
    mid = (left + sep) / 2
    label(mid, 308, "KL grades 0–4", 20, "b")
    cells(mid, 331, 5, blue, 23, 22)
    label((sep + W - left) / 2, 305, "OARSI grades 0–3", 20, "b")
    step = (W - left - sep - 16) / 6
    for j, name in enumerate(["JSNL", "JSNM", "OSFL", "OSFM", "OSTL", "OSTM"]):
        cx = sep + 8 + (j + 0.5) * step
        label(cx, 328, name, 18.5)
        cells(cx, 341, 4, peach, 17, 16)
    c.showPage()
    c.save()
    ET.indent(svg)
    ET.ElementTree(svg).write(
        destination.with_suffix(".svg"), encoding="utf-8", xml_declaration=True
    )
