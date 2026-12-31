"""Figure 7 and Figure 4 panels derived entirely from the frozen selection."""

import numpy as np
from reportlab.lib.colors import HexColor

from kneeoa.numerics.bundle import require

from .drawing import BLUE, GREEN, PEACH, RED, TEAL, YELLOW, Drawing, K, W, tint


class Attribution(Drawing):
    def draw6(self, a):
        # Columns are knees. Discordant folds are identified inside the upper-left corner.
        left = 57
        slot = 51
        width = slot - 2
        rb = 37.5
        self.begin(6, 193, 517)
        for i, (start, count) in enumerate([(0, 1), (1, 2), (3, 2), (5, 2), (7, 2)]):
            xx = left + slot * start
            self.t(xx + slot * count / 2 - 1, 5.5, "KL " + str(i), 9.1, "bold")
            self.path([(xx, 11.5), (xx + count * slot - 2, 11.5)], K, 0.52)
        self.t(52, 19.0, "JSNM / JSNL", 8.45, "serif", "r")
        for k, case in enumerate(a["cases"]):
            x = left + slot * k
            self.t(x + width / 2, 19.0, f"{case[1]} / {case[2]}", 8.05, "serif")
        for r, (j, name) in enumerate(
            [
                (0, "Radiograph"),
                (3, "Tiulpin 2018 ×3"),
                (1, "Ours KL-only"),
                (2, "Ours Joint"),
            ]
        ):
            y = 26 + rb * r
            self.t(52, y + 16.7, name, 8.5, "italic", "r", lim=52)
            for k, case in enumerate(a["cases"]):
                bg = a[f"bg{k}"]
                ar = bg if j == 0 else a[f"cam{k}_{j - 1}"]
                ht = width * ar.shape[0] / ar.shape[1]
                require(ht < rb - 0.7, "Panel taller than allocated space")
                xx = left + slot * k
                yy = y + (rb - ht) / 2
                self.img(ar, xx, yy, width)
                self.box(xx, yy, width, ht, None, K, 0.42)
                if j and case[j + 2] != 5:
                    self.tag(xx + 7.9, yy + 4.8, str(case[j + 2]) + "/5", 6.6)
        self.tag(9, 185, "n/5", 7.1)
        self.t(22, 185, "Folds with correct KL predictions", 8.45, "serif", "l")
        self.t(260, 185, "M = medial, L = lateral", 8.35, "serif")
        self.t(420, 185, "Relative intensity", 8.35, "serif", "r")
        self.t(430, 185, "0", 8)
        self.img(
            tint(np.full((1, 200), 211, "uint8"), np.linspace(0, 1, 200)[None]),
            437,
            182,
            65,
            6,
        )
        self.t(509, 185, "1", 8)
        self.end()

    def draw7(self, a):
        for k in (0, 1):
            w = 215
            h = 561 * w / 826
            self.begin("7" + ("a", "b")[k], h, w)
            z = a[f"mask{k}"]
            bg = a["bg5"]
            # Use the same support arrays, with outlines and text independent of the labels in LaTeX.
            col = np.repeat((bg / 255)[:, :, None], 3, axis=2)
            palette = (
                [BLUE, YELLOW] if not k else [GREEN, GREEN, PEACH, PEACH, BLUE, BLUE]
            )
            for j, co in enumerate(palette):
                mask = z == j + 1
                col[mask] = 0.21 * col[mask] + 0.79 * np.array(HexColor(co).rgb())
            self.img(np.rint(col * 255).astype("uint8"), 0, 0, w)
            if not k:
                p = (a["points"][[18, 55]] + 0.5) * w / 826

                def xx(yy, p=p):
                    return p[0, 0] + (p[1, 0] - p[0, 0]) * (yy - p[0, 1]) / (
                        p[1, 1] - p[0, 1]
                    )

                self.path([(xx(0), 0), (xx(h), h)], W, 2.0)
                self.path([(xx(0), 0), (xx(h), h)], TEAL, 1.45, (4, 2.5))
                for j, (px, py) in enumerate(p):
                    self.dot(px, py, 2.1, RED, W, 0.65)
                    tx = px + (-14 if j == 0 else 14)
                    ty = py + (-13 if j == 0 else 15)
                    self.path([(px, py), (tx, ty)], RED, 0.82)
                    self.box(tx - 7, ty - 5.6, 14, 11.2, W)
                    self.t(tx, ty, [18, 55][j], 8.9, "bold", col=RED)
                for px, name in [(53, "Lateral"), (154, "Medial")]:
                    self.t(px, 69, name, 11, "bold")
            else:
                for j, name in enumerate(
                    ["OSFL", "OSFM", "OSTL", "OSTM", "JSNL", "JSNM"]
                ):
                    x, y = [
                        (37, 43),
                        (179, 45),
                        (31, 94),
                        (173, 91),
                        (66, 68),
                        (136, 68),
                    ][j]
                    # Labels remain vector text, with no changes to region boundaries.
                    self.t(x, y, name, 9.0, "bold")
            self.end()
