"""Recover private panels from the fixed preselected knees and clean prediction caches."""

import csv

import cv2
import numpy as np
import pydicom
from scipy.special import softmax

from kneeoa.explainability import figures, release, workflow
from kneeoa.methods.ours.p0 import sha
from kneeoa.methods.ours.preprocessing.patch_extraction import PATCH_POINT_INDICES
from kneeoa.numerics.bundle import require, verify
from kneeoa.numerics.cache import inputs


def grid41(points, left):
    """5 x 9 grid without the corners, aligned with the tibial plateau."""
    center = points[[12, 24, 47, 63]].mean(axis=0)
    axis = points[63] - points[47]
    normal = (-1 if left else 1) * np.array([-axis[1], axis[0]])
    return np.stack(
        [
            center + (u * axis + v * normal) / 8
            for v in range(-2, 3)
            for u in range(-4, 5)
            if (abs(u), abs(v)) != (4, 2)
        ]
    )


def context(source, points, width, left):
    """Expand the display crop for all landmarks. No resampling of input patches."""
    ds = pydicom.dcmread(source)
    image = ds.pixel_array.astype(float)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        image = -image
    grid = grid41(points, left)
    rect = np.vstack([points[PATCH_POINT_INDICES], grid])
    mid = (rect.min(0) + rect.max(0)) / 2
    wh = 2 * np.maximum(
        abs(rect - mid).max(0) + width * 0.62, abs(points - mid).max(0) + width * 0.18
    )
    side = int(np.ceil(max(wh)))
    x, y = (mid - side / 2).astype(int)
    require(min(x, y) >= 0, "Crop starts outside image")
    image = image[y : y + side, x : x + side]
    require(image.shape == (side, side), "Truncated demonstration image")
    lo, hi = np.percentile(image, [0.2, 99.8])
    require(hi > lo, "Constant demonstration image")
    image = np.uint8(255 * np.clip((image - lo) / (hi - lo), 0, 1))
    landmarks = points - [x + 0.5, y + 0.5]
    grid = grid - [x + 0.5, y + 0.5]
    if left:
        image = image[:, ::-1]
        for coords in (landmarks, grid):
            coords[:, 0] = side - 1 - coords[:, 0]
    return {
        "context": image,
        "landmarks": landmarks,
        "coords": landmarks[PATCH_POINT_INDICES],
        "grid": grid,
        "length": width,
    }


def overview(source, metadata, points, left, panel):
    """Extend the display to all 74 landmarks, retaining the original window level."""
    require(points.shape == (74, 2), "Expected 74 landmarks")
    padding = 2 * round(workflow.width(metadata))
    start = np.floor(points.min(0) - padding).astype(int)
    end = np.ceil(points.max(0) + padding).astype(int)
    width, height = end - start
    dataset = pydicom.dcmread(source)
    image = dataset.pixel_array.astype(float)
    if dataset.PhotometricInterpretation == "MONOCHROME1":
        image = -image
    require(
        (start >= 0).all() and (end <= image.shape[::-1]).all(),
        "Truncated landmark view",
    )
    projection = panel["projection"]
    _, (x0, y0) = figures.radiograph_crop(source, metadata, projection, left)
    h, w = panel["gray"].shape
    low, high = np.percentile(image[y0 : y0 + h, x0 : x0 + w], [0.2, 99.8])
    crop = image[start[1] : end[1], start[0] : end[0]]
    gray = np.uint8(255 * np.clip((crop - low) / (high - low), 0, 1))
    landmarks = points - start - 0.5
    lo, _, y, x, _, _, mil, _, ours, _ = projection
    px, py = x + lo[0] - start[0], y + lo[1] - start[1]
    if left:
        gray = gray[:, ::-1]
        px = width - 1 - px
        landmarks[:, 0] = width - 1 - landmarks[:, 0]
    require(
        px[mil].min() >= 0
        and px[mil].max() < width
        and py[mil].min() >= 0
        and py[mil].max() < height,
        "Truncated MIL field",
    )
    field = np.zeros(gray.shape, np.float32)
    field[py[mil], px[mil]] = ours[:, 5:].mean(1)
    display, _ = figures.display_b(field[None], panel["sigma"])
    # The wider view must agree pixel for pixel with the selected Fig. 7 panel.
    dx, dy = np.rint(landmarks[0] - panel["points"][0]).astype(int)
    common = np.s_[dy : dy + h, dx : dx + w]
    for large, small in (
        (gray, panel["gray"]),
        (field, panel["values"][1]),
        (display[0], panel["display"][1]),
    ):
        require(np.array_equal(large[common], small), "Figure 1 and Figure 7 disagree")
    return dict(
        bf_gray=gray, bf_joint=figures.tint(gray, display[0]), bf_points=landmarks
    )


def example(archive, cfg, data, maps, index, panel):
    # KL 3 with medial narrowing in column six. Patch overlays use the first Joint
    # fit and the final whole-knee panel uses the five-fit display map.
    key = data["ids"][index]
    archive.update(
        context(
            cfg["dicom"] / (key[:-2] + ".dcm"),
            data["points"][index],
            workflow.width(data["metadata"][index]),
            key.endswith("_L"),
        )
    )
    archive.update(
        overview(
            cfg["dicom"] / (key[:-2] + ".dcm"),
            data["metadata"][index],
            data["points"][index],
            key.endswith("_L"),
            panel,
        )
    )
    archive.update(
        points=panel["points"],
        patches=data["mil"][index],
        raw1=maps[1][index, 0],
        indices=PATCH_POINT_INDICES,
        raw=figures.tint(panel["gray"], panel["values"][1]),
    )
    _, _, _, _, medial, regional, support, *_ = panel["projection"]
    for number, regions in enumerate(((~medial, medial), regional)):
        mask = np.zeros_like(panel["gray"])
        for label, region in enumerate(regions, 1):
            valid = support & region
            mask[panel["y"][valid], panel["x"][valid]] = label
        archive[f"mask{number}"] = mask


class Provenance:
    def __init__(self):
        self.sources = {}


def recover(config, private_config, numbers):
    cv2.setNumThreads(1)
    cfg = workflow.configure(private_config.resolve())
    require(
        "selection" in cfg and sha(cfg["selection"]) == release.SELECTION,
        "The exact author panels require the approved private selection",
    )
    provenance = Provenance()
    private, data, key, _ = inputs(config, provenance, "anatomy")
    require(
        workflow.inputs_signature(cfg, workflow.protocol(cfg))
        == provenance.sources["inputs"],
        "Image or landmark sources changed",
    )
    for stage in ("coverage", "geometry", "quantus"):
        sources = verify(numbers / stage)["sources"]
        require(
            all(
                sources[k] == provenance.sources[k]
                for k in ("inputs", "clean_key", *(f"clean{i}" for i in workflow.FOLDS))
            ),
            "Mixed numerical and visual inputs",
        )
    maps, logits = workflow.load_clean(private, key, data["ids"])
    names = cfg["selection"].read_text().splitlines()
    selected = figures.validate_cases(names, data["ids"], data["grade"], data["aux"])
    predicted = softmax(logits[selected], axis=-1).mean(1).argmax(-1)
    require(
        (predicted == data["grade"][selected, None]).all(),
        "Selection decisions changed",
    )
    record = config["hirescam"] / "statistics/Figure_6_selection.csv"
    audit = [None] * len(selected)
    if record.is_file():
        with record.open(newline="") as stream:
            audit = list(csv.DictReader(stream))
    archive, cases = {}, []
    for column, (i, reference) in enumerate(zip(selected, audit, strict=True)):
        panel = figures.panel(cfg, data, maps, i)
        gray = panel["gray"]
        archive[f"bg{column}"] = gray
        counts = (logits[i].argmax(-1) == data["grade"][i]).sum(0)
        if reference is not None:
            identity = [column + 1, data["grade"][i], *data["aux"][i, :2]]
            require(
                identity
                == [int(reference[k]) for k in ("column", "KL", "JSNM", "JSNL")],
                "Selection order mismatch",
            )
            require(
                list(counts)
                == [int(reference[model + "_correct"]) for model in workflow.MODELS],
                "Fit count mismatch",
            )
        for j in range(len(workflow.MODELS)):
            display = panel["display"][j]
            require(display.max() == 1 and display.min() >= 0, "Invalid B display")
            archive[f"cam{column}_{j}"] = figures.tint(gray, display)
        cases.append([data["grade"][i], *data["aux"][i, :2], *counts])
        if column == 5:
            require(
                gray.shape == (561, 826)
                and logits[i, 0, 1].argmax() == data["grade"][i],
                "Diagram geometry or first-fit target changed",
            )
            example(archive, cfg, data, maps, i, panel)
    archive["cases"] = np.array(cases)
    return archive
