"""Deterministic joint grid for the P0 placement control, in original DICOM pixels."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np
import pydicom

from kneeoa.methods.tiulpin2020.roi import bilateral
from kneeoa.methods.tiulpin2020.sources import index_sources

from .p0 import read, sha
from .p0_fit import dump
from .preprocessing.patch_extraction import (
    PATCH_AREA_PX,
    PATCH_POINT_INDICES,
    TARGET_PATCH_SIZE,
    create_patches_for_knee,
    process_xray,
)

KIND = "grid41_v1"
OFFSETS = np.array([(i, j) for j in range(-2, 3) for i in range(-4, 5) if (abs(i), abs(j)) != (4, 2)])


def centers(points, side):
    """Row-major after display mirroring, lateral to medial within each row."""
    if side not in ("L", "R") or points.shape != (74, 2) or not np.isfinite(points).all():
        raise ValueError("Expected 74 finite landmarks and a knee side")
    center = points[[12, 24, 47, 63]].mean(axis=0)
    x, y = points[63] - points[47]
    if math.hypot(x, y) < 8:
        raise ValueError("Degenerate plateau")
    down = np.array([-y, x]) * (-1 if side == "L" else 1)
    return center + OFFSETS @ np.array([[x, y], down]) / 8


def geometry(points, side, shape):
    h, w = shape
    half = math.sqrt(PATCH_AREA_PX / (3560 * 4320)) * math.sqrt(h * w) / 2
    grid = centers(points, side)
    # int() agrees with patchFromPoint. Never silently clip, pad or drop a knee.
    if np.any(np.trunc(grid - half) < 0) or np.any(np.trunc(grid + half) > (w, h)) or half < 1:
        raise ValueError("Grid extends outside image")
    return grid, half


def crops(image, points, side, reference):
    """Replay anatomical crops as an image/side/scale check before changing centers."""
    grid, half = geometry(points, side, image.shape)

    def extract(p, indices):
        values, found = create_patches_for_knee(
            image, p, indices, half, TARGET_PATCH_SIZE, horizontally_flip=side == "L"
        )
        if len(found) != 41:
            raise ValueError("Incomplete bag")
        return np.asarray(values, dtype=np.float32)[..., None]

    old = extract(points, PATCH_POINT_INDICES)
    np.testing.assert_allclose(
        old, reference, rtol=0, atol=0.05, equal_nan=False, err_msg="P0 anatomical replay failed"
    )
    patches = extract(grid, range(41))
    if not np.isfinite(patches).all() or not np.ptp(patches):
        raise ValueError("Invalid grid intensities")
    return patches, grid


def inventory(images, points, protocol):
    index = index_sources(Path(images), Path(points), None)
    patients = {}
    for key, _ in protocol["ordered_eligible"]:
        pid = key[:-2]
        if len(index[pid]) != 1:
            raise ValueError(f"{pid}: expected one DICOM, found {len(index[pid])}")
        patients.setdefault(pid, []).append(key)
    return [(index[pid][0], keys) for pid, keys in patients.items()]


def build(path, source, entries):
    """Make one private H5. Read and normalize each bilateral radiograph once."""
    with h5py.File(source, "r") as ref, h5py.File(path, "x") as dst:
        dst.attrs["patch_experiment"] = KIND
        dst["patient_ids_order"] = ref["patient_ids_order"].asstr()[:].tolist()
        dst["grid_offsets"] = OFFSETS
        for n, ((file, base), keys) in enumerate(entries, 1):
            try:
                pts = bilateral(base)
                image = process_xray(pydicom.dcmread(file).pixel_array, 5, 99, 65535)
                for key in keys:
                    side = key[-1]
                    src = ref[key]
                    np.testing.assert_array_equal(
                        src["patch_source_point_indices"][:].reshape(-1), PATCH_POINT_INDICES
                    )
                    data, xy = crops(image, pts[side], side, src["patches"][:])
                    g = dst.create_group(key)
                    g["patches"] = data
                    g["centers_xy"] = xy
                    for name in ("kl_grade", "aux_feature"):
                        g[name] = src[name][:]
            except Exception as exc:
                raise RuntimeError(f"Grid preparation failed for {file.name}: {exc}") from exc
            if n % 100 == 0 or n == len(entries):
                print(
                    f"Anatomical replay and grid extraction: {n}/{len(entries)} radiographs", flush=True
                )


def cache(out, source, images, points, protocol, identity):
    folder = out / "cache"
    if not folder.exists():
        entries = inventory(images, points, protocol)
        cv2.setNumThreads(1)
        with TemporaryDirectory(dir=out) as tmp:
            work = Path(tmp) / "cache"
            work.mkdir()
            build(work / "grid.h5", source, entries)
            dump(
                work / "verified.json",
                dict(
                    inputs=identity,
                    sha256=sha(work / "grid.h5"),
                    knees=len(protocol["ordered_eligible"]),
                ),
            )
            work.rename(folder)
    meta = read(folder / "verified.json")
    path = folder / "grid.h5"
    if meta["inputs"] != identity or sha(path) != meta["sha256"]:
        raise ValueError("Grid cache changed or belongs to another run")
    return path
