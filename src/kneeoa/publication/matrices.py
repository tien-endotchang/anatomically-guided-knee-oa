"""Figures 4, 5, S1 and S2. Fixed grade order and one scale per sheet."""

import csv

import numpy as np
from reportlab.lib.colors import Color

from kneeoa.numerics.archives import FEATURES
from kneeoa.numerics.bundle import require, verify

from .drawing import Drawing, K, rgb


def check_cells(batch, actual, predicted, n):
    require(
        [(int(v[actual]), int(v[predicted])) for v in batch]
        == [(i, j) for i in range(n) for j in range(n)],
        "Unexpected confusion matrix order",
    )
    counts = np.array(
        [int(v.get("pooled_count", v.get("five_fit_count"))) for v in batch]
    ).reshape(n, n)
    frac = np.array(
        [
            float(v["fraction"]) if "fraction" in v else float(v["row_pct"]) / 100
            for v in batch
        ]
    ).reshape(n, n)
    require(
        (counts.sum(axis=1) % 5 == 0).all(),
        "Five fits must have identical reference grade counts",
    )
    if "grade_n" in batch[0]:
        require(
            all(
                5 * int(v["grade_n"]) == counts[int(v[actual])].sum()
                and 5 * int(v["knees"]) == counts.sum()
                for v in batch
            ),
            "Grade support mismatch",
        )
    require(
        (counts >= 0).all()
        and (counts.sum(1) > 0).all()
        and np.allclose(
            frac, counts / counts.sum(1, keepdims=True), atol=1e-12, rtol=0
        ),
        "Incorrect confusion matrix percentages",
    )


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


GREENS = (
    np.array(
        [
            (247, 252, 245),
            (229, 245, 224),
            (199, 233, 192),
            (161, 217, 155),
            (116, 196, 118),
            (65, 171, 93),
            (35, 139, 69),
            (0, 109, 44),
            (0, 68, 27),
        ],
        float,
    )
    / 255
)


def shade(percent):
    u = np.clip(percent, 0, 100) * 0.08
    j = min(int(u), 7)
    return Color(*(GREENS[j] + (u - j) * (GREENS[j + 1] - GREENS[j])))


class Matrices(Drawing):
    def render(self, numbers, include_extra=False):
        for name in ("kl", "oarsi"):
            verify(numbers / name)
        self.kl = rows(numbers / "kl/kl_confusion.csv")
        self.oarsi = rows(numbers / "oarsi/oarsi_confusion.csv")
        require(
            len(self.kl) == 700 and len(self.oarsi) == 96,
            "Expected both cohorts and six features",
        )
        self.matrices(4, "oai", [1, 2, 3, 4, 5, 7, 6, 9], 4)
        self.matrices(5, "oai", [h.upper() for h in FEATURES], 2)
        self.matrices("S1", "most", range(1, 15), 4)
        self.matrices("S2", "oai", [8], 1)
        if include_extra:
            self.matrices("4_all", "oai", list(range(1, 10)), 3)

    def colorbar(self, x, y, w, h):
        self.canvas.saveState()
        cp = self.canvas.beginPath()
        cp.rect(x, self.height - y - h, w, h)
        self.canvas.clipPath(cp, stroke=0, fill=0)
        self.canvas.linearGradient(
            x, self.height - y - h, x, self.height - y, [Color(*v) for v in GREENS]
        )
        self.canvas.restoreState()
        self.box(x, y, w, h, None, K, 0.48)
        for i in [0, 25, 50, 75, 100]:
            yy = y + h * (1 - i / 100)
            self.path([(x + w, yy), (x + w + 1.6, yy)], K, 0.45)
            self.t(x + w + 3, yy, str(i), 6.45, "matrix", "l")

    def vertical(self, x, y, s, size):
        self.canvas.saveState()
        self.canvas.translate(x, self.height - y)
        self.canvas.rotate(90)
        self.canvas.setFillColor(rgb(K))
        self.canvas.setFont("matrix", size)
        self.canvas.drawCentredString(0, -size * 0.335, s)
        self.canvas.restoreState()

    def matrices(self, n, ds, ids, cols):
        feature = n == 5
        ref = self.oarsi if feature else self.kl
        sz = 4 if feature else 5
        w, h, gap, gy = {
            4: (104, 95, 12, 25),
            5: (104, 104, 15, 25),
            "S1": (104, 96, 12, 25),
            "S2": (116, 105, 13, 25),
            "4_all": (122, 101, 18, 26),
        }[n]
        nc = (len(ids) + cols - 1) // cols
        W = cols * w + (cols - 1) * gap + 66
        span = nc * h + (nc - 1) * gy
        self.begin(n, span + 44, W)
        for j, ident in enumerate(ids):
            if feature:
                batch = [r for r in ref if r["panel"] == ident]
                check_cells(batch, "true", "predicted", sz)
                name = (
                    ident
                    + "  (n = "
                    + format(sum(int(r["pooled_count"]) for r in batch) // 5, ",")
                    + ")"
                )
                z = np.array([float(r["fraction"]) * 100 for r in batch]).reshape(
                    sz, sz
                )
            else:
                batch = [
                    r
                    for r in ref
                    if r["dataset"] == ds and int(r["table_row"]) == ident
                ]
                check_cells(batch, "truth", "prediction", sz)
                name = (
                    batch[0]["model"]
                    .replace(" x3", " ×3")
                    .replace("Ours KL", "Ours KL-only")
                    .replace("2020 KL", "2020 KL-only")
                )
                name = name.replace("Tiulpin 2020 KL-only", "Tiulpin 2020 KL").replace(
                    "DenseNet121-DRS", "DenseNet121 ×3"
                )
                z = np.array([float(r["row_pct"]) for r in batch]).reshape(sz, sz)
            require(np.max(abs(z.sum(1) - 100)) < 1e-8, "Invalid matrix row")
            v, u = divmod(j, cols)
            x = 25 + u * (w + gap)
            y = 15 + v * (h + gy)
            cw = w / sz
            ch = h / sz
            self.t(x + w / 2, y - 9, name, 9.5 if n == 5 else 8.75, "matrix", lim=w + 7)
            for i in range(sz):
                if v == nc - 1 or j + cols >= len(ids):
                    self.t(x + (i + 0.5) * cw, y + h + 6.8, i, 7.6, "matrix")
                if u == 0:
                    self.t(x - 6.6, y + (i + 0.5) * ch, i, 7.6, "matrix")
                for b, val in enumerate(z[i]):
                    xx = x + b * cw
                    yy = y + i * ch
                    self.box(xx, yy, cw + 0.07, ch + 0.07, shade(val))
                    fg = "#ffffff" if val > 61 else "#002c10"
                    self.t(
                        xx + 0.5 * cw,
                        yy + 0.5 * ch,
                        f"{val:.1f}",
                        9.6 if n == 5 else (8.55 if feature else 7.62),
                        "matrix",
                        "c",
                        fg,
                        cw - 0.25,
                    )
            self.box(x, y, w, h, None, K, 0.55)
        title = "OARSI" if feature else "KL"
        self.vertical(5.8, 15 + span / 2, "Reference " + title + " grade", 8.65)
        self.t((W - 16) / 2, span + 37, "Predicted " + title + " grade", 8.65, "matrix")
        self.colorbar(W - 29, 16, 7, span - 3)
        self.t(W - 24, 6, "%", 8.75, "matrix")
        self.end()
