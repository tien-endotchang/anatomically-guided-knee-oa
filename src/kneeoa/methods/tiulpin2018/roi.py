"""BoneFinder localization and DeepKnee-style radiograph processing."""
import cv2
import numpy as np
import pydicom
from PIL import Image, ImageEnhance


def landmarks(path, count=74):
    text = path.read_text()
    if '{' not in text or '}' not in text:
        raise ValueError(f'Missing point delimiters in {path}')
    body = text.split('{', 1)[1].split('}', 1)[0]
    xy = np.array([[float(v) for v in line.split()] for line in body.splitlines() if line.strip()])
    if xy.shape != (count, 2) or not np.isfinite(xy).all():
        raise ValueError(f'Expected {count} finite coordinate pairs in {path}')
    return xy


def bilateral(base):
    joined = base.with_name(base.name + '.pts')
    combined = landmarks(joined, 148).reshape(2, 74, 2) if joined.is_file() else None
    sides = {}
    for i, side in enumerate('LR'):
        path = base.with_name(f'{base.name}_{side}.pts')
        points = landmarks(path) if combined is None or path.exists() else combined[i]
        if combined is not None and not np.allclose(points, combined[i], rtol=0, atol=1e-4):
            raise ValueError(f'Conflicting combined and split landmarks for {path}')
        sides[side] = points
    return sides


def orientation(sides):
    left, right = (sides[s][:, 0] for s in 'LR')
    if left.max() < right.min():
        return 'reversed_x'
    if left.min() <= right.max():
        return 'overlap_x'
    return 'standard'


def read_xray(path):
    ds = pydicom.dcmread(path)
    photo = ds.PhotometricInterpretation
    if photo not in ('MONOCHROME1', 'MONOCHROME2'):
        raise ValueError(f'Unexpected photometric interpretation {photo}')
    for tag in ('ImagerPixelSpacing', 'PixelSpacing'):
        try:
            spacing = np.asarray(ds.get(tag), dtype=float)
        except (ValueError, TypeError):
            # Some OAI headers store both values in one space-delimited string.
            continue
        if spacing.shape == (2,) and np.isfinite(spacing).all() and (spacing > 0).all():
            break
    else:
        raise ValueError('Missing valid DICOM pixel spacing')
    image = ds.pixel_array.astype(np.float64)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError('Expected a single finite 2D radiograph')
    if photo == 'MONOCHROME1':
        image = image.max() - image
    lo, hi = np.percentile(image, (5, 99))
    if hi <= lo:
        raise ValueError('No image contrast after clipping')
    np.clip(image, lo, hi, out=image)
    image -= lo
    image /= hi - lo
    image *= 65535
    return image, dict(spacing_mm=spacing.tolist(), spacing_tag=tag, photo=photo,
                       image_shape=list(image.shape), clip=[float(lo), float(hi)])


def extract(image, points, spacing, side):
    """Return a canonical left-to-right lateral/medial ROI and its source geometry."""
    if side not in ('L', 'R'):
        raise ValueError('Unknown side')
    lo, hi = points.min(axis=0), points.max(axis=0)
    if np.any(hi <= lo):
        raise ValueError('Degenerate landmark box')
    x, y = np.floor((lo + hi) / 2).astype(int).tolist()
    h, w = image.shape
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError('Landmark center outside image')
    # DICOM spacing is row, column. DeepKnee truncates odd sizes to even.
    dy, dx = (np.rint(140 / np.asarray(spacing)).astype(int) // 2).tolist()
    if min(dx, dy) < 1 or dx > w or dy > h:
        raise ValueError('Implausible ROI dimensions')
    x0, y0, x1, y1 = x-dx, y-dy, x+dx, y+dy
    pad = [max(0, -x0), max(0, -y0), max(0, x1-w), max(0, y1-h)]
    region = image[max(y0, 0):y1, max(x0, 0):x1]
    if np.ptp(region) == 0:
        raise ValueError('Constant knee ROI')
    if any(pad):
        region = np.pad(region, ((pad[1], pad[3]), (pad[0], pad[2])))
    roi = cv2.resize(region, (350, 350), interpolation=cv2.INTER_CUBIC)
    roi -= roi.min()
    roi /= roi.max()
    roi = np.rint(roi * 65535).astype(np.uint16)
    if side == 'L':
        roi = np.fliplr(roi).copy()
    return roi, dict(box_xyxy=[x0, y0, x1, y1], pad_ltrb=pad, flipped=side == 'L')


def patch_pair(roi, rng=None):
    """Pass a seeded random.Random for training. Default is fixed inference."""
    if roi.shape != (350, 350) or roi.dtype != np.uint16:
        raise ValueError('Expected a 350 x 350 uint16 knee ROI')
    image = Image.fromarray((255 * (roi.astype(np.float64) / 65535)).astype(np.uint8))
    x = y = 25
    if rng is not None:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(.7, 1.3))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(.7, 1.3))
        image = image.rotate(rng.uniform(-15, 15), resample=Image.Resampling.BICUBIC)
        gamma = .5 + 2.5 * rng.random()  # Effective range in the original training code.
        image = Image.fromarray(((np.asarray(image) / 255.) ** gamma * 255).astype(np.uint8))
        x, y = rng.randint(6, 20), rng.randint(6, 20)
    knee = np.asarray(image)[y:y+300, x:x+300]
    strip = knee[100:228]
    return np.stack((strip[:, :128], strip[:, -128:][:, ::-1]))
