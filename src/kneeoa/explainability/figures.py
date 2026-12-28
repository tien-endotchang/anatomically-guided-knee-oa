"""Figures 6 and 7. No display-transformed array enters either table."""
import matplotlib as mpl
import numpy as np
import pandas as pd
import pydicom
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter
from scipy.special import softmax

from .geometry import REGIONS
from .anatomy import REGION_ORDER, grid, native_scores
from .workflow import MODELS, width

INK = "#132e41"
TEAL = "#006459"
COLORS = ("#ec7740", "#c63574", "#14a28b", "#8854c4", "#3982da", "#e7b220")


STRATA = [(0, 0, 0)] + [(kl, m, l) for kl in range(1, 5)
                       for m, l in [(max(1, kl-1), 0), (0, max(1, kl-1))]]


def validate_cases(cases, ids, kl, aux):
    positions = {name: i for i, name in enumerate(ids)}
    if not all(name in positions for name in cases):
        raise ValueError("Figure 6 knee outside the test set")
    indices = [positions[k] for k in cases]
    if len({k[:-2] for k in cases}) != 9 or [(kl[i], *aux[i, :2]) for i in indices] != STRATA:
        raise ValueError("Expected nine distinct participants in Figure 6 stratum order")
    return indices


def radiograph_crop(source, row, projection, left):
    """Use both footprints for the crop. No attribution intensities enter the background."""
    dicom = pydicom.dcmread(source)
    image = dicom.pixel_array.astype(float)
    if list(image.shape) != row["image_shape"]:
        raise ValueError("DICOM geometry mismatch")
    if dicom.PhotometricInterpretation == "MONOCHROME1":
        image = -image
    lo, _, y, x, _, _, mil, paired, _, _ = projection
    ox, oy = x[mil] + lo[0], y[mil] + lo[1]
    tx, ty = x[paired] + lo[0], y[paired] + lo[1]
    # Center on the landmark patch bounding box and extend to cover both branch windows.
    width, height = np.ptp(ox) + 1, np.ptp(oy) + 1
    w = int(width * 1.09)
    h = max(int(w * .68), height + 10)
    cx = ox.min() - (w - width)//2 + w//2
    cy = oy.min() - (h - height)//2 + h//2
    w = max(w, 2 * max(cx - tx.min(), tx.max() - cx + 1) + 6,
            int(np.ceil((2 * max(cy - ty.min(), ty.max() - cy + 1) + 6) / .68)))
    h = max(h, int(w * .68))
    x0, y0 = cx - w//2, cy - h//2
    crop = image[y0:y0+h, x0:x0+w]
    if crop.shape != (h, w):
        raise ValueError("Crop exceeds DICOM bounds")
    low, high = np.percentile(crop, [.2, 99.8])
    if high <= low:
        raise ValueError("Flat radiograph crop")
    gray = np.uint8(255 * np.clip((crop - low) / (high - low), 0, 1))
    return (gray[:, ::-1] if left else gray), (x0, y0)


def display_b(fields, sigma):
    """Smooth each five-fit field in source pixels, then scale that field by one whole-knee peak."""
    blurred = np.stack([gaussian_filter(field.astype(float), sigma, mode="reflect") for field in fields])
    peaks = blurred.max((1, 2))
    if not np.isfinite(peaks).all() or (peaks <= 0).any():
        raise ValueError("Invalid display field")
    return (blurred / peaks[:, None, None]).astype(np.float32), peaks


def tint(gray, values):
    a = values[:, :, None]
    return np.rint(gray[:, :, None].astype("f") * (1-a) + a * np.array([220, 18, 8], "f")).astype("uint8")


def panel(cfg, data, maps, i):
    k = data["ids"][i]
    points = data["points"][i]
    row = data["metadata"][i]
    w = width(row)
    source = cfg["dicom"] / (k[:-2] + ".dcm")
    projection = grid(data, maps, i)
    gray, (left, top) = radiograph_crop(source, row, projection, k.endswith("_L"))
    lo, _, y, x, _, _, a, b, ours, theirs = projection
    xx, yy = x + lo[0] - left, y + lo[1] - top
    pts = points - [left + .5, top + .5]
    if k.endswith("_L"):
        xx = gray.shape[1] - 1 - xx
        pts[:, 0] = gray.shape[1] - 1 - pts[:, 0]
    if xx.min() < 0 or yy.min() < 0 or xx.max() >= gray.shape[1] or yy.max() >= gray.shape[0]:
        raise ValueError("Projection outside the radiograph crop")
    fields = np.zeros((3, *gray.shape), np.float32)
    for j, (mask, values) in enumerate(((a, ours[:, :5]), (a, ours[:, 5:]), (b, theirs))):
        fields[j, yy[mask], xx[mask]] = values.mean(1)
    sigma = (round(w) - 1) / 8
    display, peaks = display_b(fields, sigma)
    return dict(gray=gray, values=fields, display=display, peaks=peaks, sigma=sigma,
                projection=projection, x=xx, y=yy, points=pts)


def save(fig, path, png=True):
    fig.savefig(path.with_suffix(".pdf"), dpi=600, metadata={"CreationDate": None})
    if png:
        fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.clear()


def sheet(panels, path, variant):
    w, h = 540, 186
    fig = Figure(figsize=(w/72, h/72))
    def label(x, y, text, size=7, bold=False, align="center", color=INK, **kw):
        fig.text(x/w, 1-y/h, text, fontsize=size, ha=align, va="center", color=color,
                 weight="bold" if bold else "normal", **kw)
    def image(x, y, sx, sy, arr):
        ax = fig.add_axes([x/w, 1-(y+sy)/h, sx/w, sy/h])
        ax.imshow(arr, interpolation="none", aspect="auto", cmap="gray", vmin=0, vmax=255)
        ax.axis("off")
    left, gap, top = 56, 1.6, 21
    width = (w-left-8*gap-.4)/9
    height = width*.68
    label(left-4, 5, "Reference", 7.2, True, "right")
    label(left-4, 14, "JSN  M / L", 6.7, False, "right")
    for j, name in enumerate(("Radiograph", *MODELS)):
        label(left-4, top+height/2+j*(height+gap), name, 7.1, True, "right")
    for col, item in enumerate(panels):
        x = left + col*(width+gap)
        label(x+width/2, 5, f"KL {item['grade']}", 8, True)
        label(x+width/2, 14, "%s / %s" % tuple(item["jsn"]), 7)
        bg = item["gray"]
        ph = width * bg.shape[0]/bg.shape[1]
        for row in range(4):
            y = top + row*(height+gap)
            img = bg if not row else tint(bg, item[variant][row-1])
            image(x, y+(height-ph)/2, width, ph, img)
            if row:
                good = (item["targets"][row-1] == item["grade"]).sum()
                if good < 5:
                    label(x+6.7, y+4.5, f"{good}/5", 6.3, True, color="white",
                          bbox=dict(facecolor=INK, edgecolor="none", pad=1.1))
    label(1, 178, "Lateral left, medial right", 6.6, align="left")
    label(103, 178, "n/5", 6.4, True, color="white", bbox=dict(facecolor=INK, edgecolor="none", pad=1))
    label(114, 178, "Fits matching reference when predictions differ", 6.6, align="left")
    label(300, 178, "Within-panel intensity" if variant == "display" else "Mean attribution", 6.6, align="left")
    label(397, 178, "0")
    image(403, 174.5, 127, 7, tint(np.full((1, 800), 195, "uint8"), np.linspace(0, 1, 800)[None]))
    label(536, 178, "1")
    save(fig, path, png=variant == "display")


def schematic(item, grades, path):
    """KL 3 medial example, using the unsmoothed KL-only scores."""
    fig = Figure(figsize=(9.6, 5.7))
    def label(x, y, s, bold=False, c=INK, size=10):
        fig.text(x, y, s, color=c, fontsize=size, weight="bold" if bold else "normal", va="center")
    _, _, _, _, med, masks, keep, _, _, _ = item["projection"]
    score = native_scores(item["projection"])[:, 0, 0]
    label(.025, .96, "A   Compartment difference", True, TEAL, 13)
    label(.515, .96, "B   Regional intensity", True, TEAL, 13)
    for j, (regions, colors) in enumerate([((~med, med), ("#188bef", "#fbb72c")), (masks, COLORS)]):
        image = np.repeat((item["gray"]/255)[:, :, None], 3, axis=-1)
        for region, color in zip(regions, colors, strict=True):
            ix = (item["y"][keep & region], item["x"][keep & region])
            image[ix] = .35*image[ix] + .65*np.array(to_rgb(color))
        ax = fig.add_axes([.025+.49*j, .375, .46, .54])
        ax.imshow(image)
        ax.axis("off")
        if not j:
            ax.set_autoscale_on(False)
            p = item["points"]
            ax.axline(p[18], p[55], color="white", lw=1.3, ls="--")
            for index, offset in ((18, 18), (55, -20)):
                ax.annotate(str(index), p[index], xytext=(13, offset), textcoords="offset points",
                            color="white", weight="bold", arrowprops=dict(arrowstyle="-", color="white"),
                            bbox=dict(fc=INK, ec="none", pad=1))
            for x, s in ((.08, "Lateral"), (.74, "Medial")):
                ax.text(x, .85, s, transform=ax.transAxes, color="white", weight="bold",
                        bbox=dict(fc=INK, ec="none", pad=2))
    label(.03, .32, "KL-only mean attribution", True)
    label(.03, .265, f"Medial − lateral    {score[0]:.4f} − {score[1]:.4f} = {score[0]-score[1]:+.4f}")
    label(.03, .20, "Reference grade differences", True)
    medial, lateral, fm, tm, tl, fl = grades
    label(.03, .145, f"JSN    {medial} − {lateral} = {medial-lateral:+d}")
    label(.03, .095, f"OS     ({fm} + {tm}) − ({fl} + {tl}) = {fm+tm-fl-tl:+d}")
    label(.03, .036, "Tied sides are excluded per endpoint.", size=9)
    for x, title in ((.52, "Region"), (.80, "Mean"), (.90, "Grade")):
        label(x, .32, title, True)
    for q, name in enumerate(REGIONS):
        y = .27 - q*.046
        label(.52, y, "■", c=COLORS[q], size=13)
        label(.55, y, name, True)
        label(.80, y, f"{score[q+2]:.4f}")
        label(.92, y, str(grades[REGION_ORDER[q]]))
    save(fig, path)


def calculate(cfg, data, maps, logits, output):
    chosen = cfg["selection"].read_text().splitlines()
    grades, aux = data["grade"], data["aux"]
    indices = validate_cases(chosen, data["ids"], grades, aux)
    correct = (softmax(logits, axis=-1).mean(1).argmax(-1) == grades[:, None]).all(1)
    if not correct[indices].all():
        raise ValueError("A fixed Figure 6 example no longer has three correct ensemble decisions")
    predicted = logits.argmax(-1)
    rows, checks, panels = [], [], []
    for col, i in enumerate(indices, 1):
        item = panel(cfg, data, maps, i)
        item.update(targets=predicted[i].T, grade=grades[i], jsn=aux[i, :2])
        panels.append(item)
        stratum = (grades == grades[i]) & (aux[:, :2] == aux[i, :2]).all(1)
        row = dict(column=col, KL=grades[i], JSNM=aux[i, 0], JSNL=aux[i, 1],
                   eligible=stratum.sum(), three_correct=(stratum & correct).sum(),
                   all_15_correct=(predicted[stratum] == grades[i]).all((1, 2)).sum())
        for m, model in enumerate(MODELS):
            row[model + "_correct"] = int((item["targets"][m] == grades[i]).sum())
            checks.append(dict(column=col, model=model, sigma_pixels=item["sigma"],
                               peak_A=item["values"][m].max(), peak_smoothed=item["peaks"][m],
                               peak_B=item["display"][m].max()))
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "statistics/Figure_6_selection.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "statistics/display_check.csv", index=False)
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        sheet(panels, output / "figures/Figure_6", "display")
        sheet(panels, output / "supplementary/Figure_6_A", "values")
        schematic(panels[5], aux[indices[5]], output / "figures/Figure_7")
