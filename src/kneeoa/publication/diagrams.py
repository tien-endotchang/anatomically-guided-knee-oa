"""Figure 1, the four patch placement panels and the two OARSI diagrams."""

import csv
import math

import numpy as np
from PIL import Image

from kneeoa.numerics.bundle import require

from .drawing import (
    RED,
    TEAL,
    Drawing,
    rgb,
    tint,
)

from .overview import TILES

INPUT_EXAMPLES = MAP_EXAMPLES = tuple(i - 1 for i in TILES)


class Diagrams(Drawing):
    def draw2(self, a):
        for j, letter in enumerate("abcd"):
            side = 125
            self.begin("2" + letter, side, side)
            self.img(a["context"], 0, 0, side)
            if j:
                sc = side / len(a["context"])
                pts = a[["", "landmarks", "coords", "grid"][j]]
                require(len(pts) == (74 if j == 1 else 41), "Unexpected marker count")
                xy = (pts + 0.5) * sc
                if j > 1:
                    d = a["length"] * sc
                    for xx, yy in xy:
                        self.box(xx - d / 2, yy - d / 2, d, d, None, "#171717", 0.36)
                for xx, yy in xy:
                    self.dot(xx, yy, 1.08 if j == 1 else 0.91, "#d00000")
            self.end()

    def both_ways(self, x1, y1, x2, y2):
        self.path([(x1, y1), (x2, y2)], TEAL, 1.35, (4.3, 3.8))
        dx, dy = (x2 - x1), (y2 - y1)
        d = math.hypot(dx, dy)
        dx /= d
        dy /= d
        for x, y, q in [(x1, y1, 1), (x2, y2, -1)]:
            self.path(
                [
                    (x + q * 3.7 * dx + 2.4 * dy, y + q * 3.7 * dy - 2.4 * dx),
                    (x, y),
                    (x + q * 3.7 * dx - 2.4 * dy, y + q * 3.7 * dy + 2.4 * dx),
                ],
                TEAL,
                1.36,
            )

    def draw3(self, a):
        # Equal-width panels. TeX controls subcaptions and float placement.
        left = right = 28
        y = 14
        w = 94
        self.begin("3a", 122, 150)
        self.img(a["context"], left, y, w)
        cx = left + w * 0.5
        cy = y + w * 0.50
        self.both_ways(cx, y + 1.6, cx, y + w - 1.6)
        self.both_ways(left + 1.5, cy, left + w - 1.5, cy)
        self.t(cx, y - 7.5, "Femoral", 8.4, "serif")
        self.t(cx, y + w + 8, "Tibial", 8.4, "serif")
        self.t(left - 2.5, cy, "Lateral", 7.8, "serif", "r")
        self.t(left + w + 2.4, cy, "Medial", 7.8, "serif", "l")
        for r, py in enumerate([cy - 13.3, cy + 14]):
            for col, px in enumerate([cx - 17, cx + 17]):
                self.t(px, py, [["OSFL", "OSFM"], ["OSTL", "OSTM"]][r][col], 9, "serif")
        self.end()
        self.begin("3b", 122, 150)
        self.img(a["context"], right, y, w)
        # Arrow tips point to the two articular margins at each site.
        for i, k, title in [(15, 50, "JSNL"), (21, 60, "JSNM")]:
            u, v = (a["landmarks"][[i, k]] + 0.5) * w / len(a["context"])
            xx = right + (u[0] + v[0]) / 2
            for py, q in ((y + u[1], 1), (y + v[1], -1)):
                self.path([(xx, py - q * 5.3), (xx, py)], RED, 1.1, arrow=False)
                self.canvas.setFillColor(rgb(RED))
                p = self.canvas.beginPath()
                p.moveTo(xx, self.height - py)
                p.lineTo(xx - 1.55, self.height - py + q * 3.5)
                p.lineTo(xx + 1.55, self.height - py + q * 3.5)
                p.close()
                self.canvas.drawPath(p, fill=1, stroke=0)
            self.t(
                xx + (-5 if i == 15 else 5),
                y + (u[1] - 12 if i == 15 else v[1] + 12),
                title,
                8.6,
                "serif",
            )
        self.end()


def parts(a, dst):
    # Export every native patch and the exact arrays used by draw1; display thumbnails never replace data.
    dst.mkdir()
    for d in ["patches", "maps", "overlays"]:
        (dst / d).mkdir(exist_ok=True)

    def save(name, ar):
        Image.fromarray(ar).save(dst / (name + ".png"))

    save("radiograph_bf74", a["bf_gray"])
    save("joint_smoothed_bf74", a["bf_joint"])
    save("radiograph", a["bg5"])
    save("joint_smoothed", a["cam5_1"])
    save("joint_unsmoothed", a["raw"])
    with (dst / "landmarks.csv").open("w") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "patch",
                "landmark_zero_based",
                "x_px",
                "y_px",
                "input_example",
                "heatmap_example",
            ]
        )
        for ix, j in enumerate(a["indices"]):
            nm = f"{ix + 1:02}"
            out.writerow(
                [
                    nm,
                    j,
                    *a["points"][j],
                    int(ix in INPUT_EXAMPLES),
                    int(ix in MAP_EXAMPLES),
                ]
            )
            patch = a["patches"][ix]
            heat = a["raw1"][ix]
            save("patches/" + nm, patch)
            save("maps/" + nm, np.rint(65535 * heat).astype("uint16"))
            save("overlays/" + nm, tint(patch, heat))
    np.savez_compressed(
        dst / "measurements.npz",
        patches=a["patches"],
        maps=a["raw1"],
        indices=a["indices"],
        bf74=a["bf_points"],
        landmarks=a["points"][a["indices"]],
    )
    import base64

    def uri(n):
        return (
            "data:image/png;base64,"
            + base64.b64encode((dst / (n + ".png")).read_bytes()).decode()
        )

    def board(name, w, h, body):
        (dst / (name + ".svg")).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            + body
            + "</svg>"
        )

    points = "".join(
        f'<circle cx="{x + 0.5}" cy="{y + 0.5}" r="10" fill="#c00000"/>'
        for x, y in a["points"][a["indices"]]
    )
    board(
        "landmarks",
        826,
        561,
        f'<image width="826" height="561" xlink:href="{uri("radiograph")}"/>' + points,
    )
    for folder, indices in [
        ("patches", INPUT_EXAMPLES),
        ("overlays", MAP_EXAMPLES),
    ]:
        board(
            folder,
            530,
            len(indices) // 3 * 180 - 10,
            "".join(
                f'<image x="{i % 3 * 180}" y="{i // 3 * 180}" width="170" height="170" xlink:href="{uri(folder + "/" + format(ix + 1, "02"))}"/>'
                for i, ix in enumerate(indices)
            ),
        )
