"""Select the same pair of raw MOST directories in all four baseline studies."""

import os
from pathlib import Path


def most_sources(cache=None, *, default_root=None):
    """Resolve both overrides together. Existing caches are verified by each method."""
    images = os.getenv("MOST_IMAGES")
    points = os.getenv("MOST_POINTS")
    if images is None and points is None:
        root = Path(os.getenv("MOST_ROOT") or default_root or Path.home() / "kneeoa-data/most")
        images = root / "preprocess_Knee_Radiographs"
        points = root / "preprocess_Points_Knee_Radiographs"
    elif not images or not points:
        raise ValueError("Set both MOST_IMAGES and MOST_POINTS or unset both to use MOST_ROOT")

    pair = Path(images).expanduser(), Path(points).expanduser()
    if cache is not None and all((cache / name).is_file() for name in ("summary.json", "manifest.json")):
        print(f"Checking existing MOST cache {cache}. Use a fresh cache for different source files.")
        return pair
    for name, directory in zip(("MOST_IMAGES", "MOST_POINTS"), pair, strict=True):
        if not directory.is_dir() or not os.access(directory, os.R_OK | os.X_OK):
            raise FileNotFoundError(f"Cannot access {name} directory: {directory}")
    print(f"MOST images: {pair[0]}\nMOST landmarks: {pair[1]}", flush=True)
    return pair
