"""BoneFinder localization and knee ROI extraction for the HCGN baseline.

Copied from kneeoa.methods.densenet_drs.roi (feature/christine-baselines, c48ce20),
itself adapted from Tiulpin 2020: the same landmark-centred, plateau-aligned
140 mm crop with neither knee mirrored. Only change: the ROI is resized to
384 x 384, the input size of the best HCGN setting (CN-Ti 384).
"""

import cv2
import numpy as np
import pydicom

# Zero-based per knee. In the combined file the right knee starts at 74.
FEMUR = (12, 24)
PLATEAU = (47, 63)
ROI_MM = 140
ROI_SIZE = 384


def landmarks(path, count=74):
    text = path.read_text()
    if "{" not in text or "}" not in text:
        raise ValueError(f"Missing point delimiters in {path}")
    body = text.split("{", 1)[1].split("}", 1)[0]
    xy = np.array(
        [[float(v) for v in line.split()] for line in body.splitlines() if line.strip()]
    )
    if xy.shape != (count, 2) or not np.isfinite(xy).all():
        raise ValueError(f"Expected {count} finite coordinate pairs in {path}")
    return xy


def bilateral(base):
    joined = base.with_name(base.name + ".pts")
    combined = landmarks(joined, 148).reshape(2, 74, 2) if joined.is_file() else None
    sides = {}
    for i, side in enumerate("LR"):
        path = base.with_name(f"{base.name}_{side}.pts")
        points = landmarks(path) if combined is None or path.exists() else combined[i]
        if combined is not None and not np.allclose(
            points, combined[i], rtol=0, atol=1e-4
        ):
            raise ValueError(f"Conflicting combined and split landmarks for {path}")
        sides[side] = points
    return sides


def orientation(sides):
    left, right = (sides[s][:, 0] for s in "LR")
    if left.max() < right.min():
        return "reversed_x"
    if left.min() <= right.max():
        return "overlap_x"
    return "standard"


def read_xray(path):
    ds = pydicom.dcmread(path)
    photo = ds.PhotometricInterpretation
    if photo not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError(f"Unexpected photometric interpretation {photo}")
    for tag in ("ImagerPixelSpacing", "PixelSpacing"):
        try:
            spacing = np.asarray(ds.get(tag), dtype=float)
        except (ValueError, TypeError):
            # Some OAI headers store both values in one space-delimited string.
            continue
        if spacing.shape == (2,) and np.isfinite(spacing).all() and (spacing > 0).all():
            break
    else:
        raise ValueError("Missing valid DICOM pixel spacing")
    image = ds.pixel_array.astype(np.float64)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a single finite 2D radiograph")
    if photo == "MONOCHROME1":
        image = image.max() - image
    return image, dict(
        spacing_mm=spacing.tolist(),
        spacing_tag=tag,
        photo=photo,
        image_shape=list(image.shape),
    )


def extract(image, points, spacing, side):
    """Map output pixel centers back to raw pixels using a physical plateau axis."""
    if side not in ("R", "L") or points.shape != (74, 2):
        raise ValueError("Expected one knee and 74 landmarks")
    scale = np.array(spacing[::-1], dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or min(scale) <= 0:
        raise ValueError("Invalid spacing")
    a, b = points[list(PLATEAU)]
    # Scheme D centers between the two bones. Only the tibia determines tilt.
    femur = points[list(FEMUR)].mean(axis=0)
    center = (femur + (a + b) / 2) / 2
    h, w = image.shape
    if not (0 <= center[0] < w and 0 <= center[1] < h):
        raise ValueError("Joint center outside radiograph")
    axis = (b - a) * scale
    if axis[0] < 0:
        axis *= -1
    width = np.linalg.norm(axis)
    if not width > 0:
        raise ValueError("Degenerate plateau")
    c, s = axis / width
    # Native-resolution square grid. Clip only exposed pixels, then bilinear resize.
    n = int(np.rint(ROI_MM / min(scale)))
    if not 2 <= n <= 2 * max(h, w):
        raise ValueError("Implausible spacing")
    basis = np.array([[c, -s], [s, c]]) / scale[:, None]

    def mapping(size):
        linear = basis * (ROI_MM / size)
        return np.column_stack([linear, center - linear.sum(1) * (size - 1) / 2])

    native = cv2.warpAffine(
        image,
        mapping(n),
        (n, n),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=float("nan"),
    )
    valid = np.isfinite(native)
    lo, hi = np.percentile(native[valid], (5, 99))
    if not hi > lo:
        raise ValueError("Insufficient contrast")
    native[~valid] = lo
    result = cv2.resize(
        np.clip((native - lo) / (hi - lo), 0, 1),
        (ROI_SIZE, ROI_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )
    roi = np.rint(result * 255).astype(np.uint8)
    # No mirroring: both knees keep the radiograph's own left-right orientation.
    return roi, dict(
        roi_to_source=mapping(ROI_SIZE).tolist(),
        plateau_indices=list(PLATEAU),
        femur_indices=list(FEMUR),
        center_xy=center.tolist(),
        flipped=False,
        clip=[float(lo), float(hi)],
        angle_deg=float(np.degrees(np.arctan2(s, c))),
        plateau_mm=float(width),
        native_size=n,
        padding_pixels=int((~valid).sum()),
    )


def check_roi(roi):
    if roi is None or roi.shape != (ROI_SIZE, ROI_SIZE) or roi.dtype != np.uint8 or not np.ptp(roi):
        raise ValueError(f"Invalid {ROI_SIZE} px ROI")
    return roi
