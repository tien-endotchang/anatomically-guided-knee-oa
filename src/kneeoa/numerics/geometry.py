"""Image-plane patch width per film and repeated spatial coverage per knee."""
import numpy as np

from kneeoa.explainability.workflow import width
from kneeoa.methods.ours.preprocessing.patch_extraction import PATCH_POINT_INDICES
from .bundle import require, scalar_rows
from .cache import inputs


def overlap(points, size, shape):
    """Use the same integer half-open crop bounds as the anatomical projection."""
    lo = (points - size/2).astype(int)
    hi = (points + size/2).astype(int)
    require(lo.min() >= 0 and (hi <= shape[::-1]).all() and (hi > lo).all(), "Invalid patch bounds")
    origin = lo.min(0)
    counts = np.zeros((hi.max(0)-origin)[::-1], np.uint8)
    for (left, top), (right, bottom) in zip(lo-origin, hi-origin, strict=True):
        counts[top:bottom, left:right] += 1
    return 100 * np.count_nonzero(counts > 1) / np.count_nonzero(counts)


def summarize(data):
    widths, fractions = {}, []
    require(len(set(PATCH_POINT_INDICES)) == 41, "Expected 41 distinct patch centers")
    for person, meta, points in zip(data["person"], data["metadata"], data["points"], strict=True):
        size = width(meta)
        sy, sx = meta["spacing_mm"]
        require(sx == sy and sx > 0, "Non-isotropic image spacing")
        require(widths.setdefault(person, size*sx) == size*sx, "Inconsistent bilateral scaling")
        fractions.append(overlap(points[PATCH_POINT_INDICES], size, meta["image_shape"]))
    return dict(knees=len(fractions), radiographs=len(widths), overlap_median_pct=np.median(fractions),
                width_quartiles_mm=np.percentile(list(widths.values()), [25, 50, 75]).tolist())


def run(config, out):
    _, data, _, _ = inputs(config, out, "anatomy")
    summary = summarize(data)
    require((summary["knees"], summary["radiographs"]) == (1794, 902), "Unexpected sample")
    out.write("patch_geometry", scalar_rows(summary))
