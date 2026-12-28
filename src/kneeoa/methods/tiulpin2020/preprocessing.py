"""Build and independently recheck the Tiulpin 2020 ROI cache."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import mkdtemp

import cv2

from kneeoa.data.cv_protocol import digest

from .roi import FEMUR, PLATEAU, bilateral, center_crop, extract, orientation, read_xray
from .sources import index_sources


def checksum(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def validate(directory, dataset, labels, sample=False):
    summary = json.loads((directory / "summary.json").read_text())
    rows = json.loads((directory / "manifest.json").read_text())
    if (
        summary["dataset"] != dataset
        or summary["sample"] != sample
        or summary["manifest_sha256"] != digest(rows)
        or not rows
    ):
        raise ValueError("Unexpected dataset, scope or manifest checksum")
    if sample:
        labels = {k: labels[k] for k in rows}
    if {k: row["kl"] for k, row in rows.items()} != labels:
        raise ValueError("Unexpected knee IDs or KL grades")
    if {p.stem for p in (directory / "roi").glob("*.png")} != set(labels):
        raise ValueError("ROI files differ from manifest")
    for key, row in rows.items():
        if row.get("plateau_indices") != list(PLATEAU):
            raise ValueError("Incompatible plateau landmarks. Rebuild in a fresh JOB.")
        if row.get("femur_indices") != list(FEMUR):
            raise ValueError("Incompatible femoral landmarks. Rebuild in a fresh JOB.")
        if row["flipped"] != key.endswith("_R"):
            raise ValueError(f"Invalid orientation metadata for {key}")
        roi = cv2.imread(str(directory / "roi" / f"{key}.png"), cv2.IMREAD_UNCHANGED)
        if roi is None or checksum(roi) != row["roi_sha256"]:
            raise ValueError(f"Corrupt ROI for {key}")
        crop = center_crop(roi)
        if checksum(crop) != row["crop_sha256"]:
            raise ValueError(f"Patch crop differs for {key}")
    return summary


def ensure_cache(
    directory,
    dataset,
    images,
    points,
    labels,
    records,
    *,
    sample=False,
    allow_build=True,
):
    """Publish verified inputs only. The study runner holds the job lock."""
    if directory.exists():
        if (directory / "summary.json").is_file() and (
            directory / "manifest.json"
        ).is_file():
            # Recheck even if verified.json exists. Never replace a corrupt complete cache.
            return validate(directory, dataset, labels, sample)
        if (
            (directory / "verified.json").exists()
            or directory.is_symlink()
            or not directory.is_dir()
        ):
            raise ValueError(
                f"Unexpected or damaged input cache at {directory}. Inspect privately."
            )
    if not allow_build:
        raise ValueError(
            f"Missing or incomplete cache at {directory}. Check preprocessing before reuse."
        )

    directory.parent.mkdir(parents=True, exist_ok=True)
    # Older runners wrote in place. Keep an interrupted attempt and its failure report.
    if directory.exists():
        backup = Path(
            mkdtemp(prefix=f"{directory.name}-incomplete-", dir=directory.parent)
        )
        directory.rename(backup / "cache")
        print("Preserved incomplete inputs at", backup / "cache", flush=True)
    attempt = Path(mkdtemp(prefix=f"{directory.name}-build-", dir=directory.parent))
    stage = attempt / "cache"
    try:
        info = prepare(stage, dataset, images, points, labels, records, sample)
        stage.rename(directory)
    except Exception:
        print(
            f"{dataset} preprocessing failed. Inspect {attempt} and the original error. "
            "Keep any cache/failures.json private.",
            flush=True,
        )
        raise
    attempt.rmdir()
    return info


def prepare(directory, dataset, images, points, labels, records, sample=False):
    sources = index_sources(images, points, records)
    wanted = defaultdict(list)
    for key in labels:
        subject, side = key.rsplit("_", 1)
        if sample and subject not in sources:
            continue
        wanted[subject].append(side)
    if not wanted:
        raise ValueError("No matching study radiographs")
    directory.mkdir(parents=True, exist_ok=False)
    failures = {}
    checks = {}
    review = {}
    for subject in sorted(wanted):
        candidates = sources.get(subject, [])
        try:
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one matching source, found {len(candidates)}"
                )
            path, base = candidates[0]
            if not path.is_file():
                raise FileNotFoundError(path)
            sides = bilateral(base)
            checks[subject] = (path, sides)
            status = orientation(sides)
            if status != "standard":
                review[subject] = status
        except (OSError, ValueError) as exc:
            failures[subject] = str(exc)
    write_json(directory / "review.json", review)
    if failures:
        write_json(directory / "failures.json", failures)
        raise ValueError(
            f"{len(failures)} source errors. See {directory}/failures.json"
        )
    (directory / "roi").mkdir()
    rows = {}
    for i, (subject, (path, sides)) in enumerate(checks.items(), 1):
        if i == 1 or i % 100 == 0:
            print(f"Processing {i}/{len(checks)} radiographs", flush=True)
        try:
            image, source = read_xray(path)
            for side in wanted[subject]:
                key = f"{subject}_{side}"
                roi, geometry = extract(image, sides[side], source["spacing_mm"], side)
                crop = center_crop(roi)
                if not cv2.imwrite(str(directory / "roi" / f"{key}.png"), roi):
                    raise OSError("PNG write failed")
                rows[key] = dict(
                    kl=labels[key],
                    source=str(path.relative_to(images)),
                    landmarks_sha256=checksum(sides[side]),
                    **source,
                    **geometry,
                    orientation=orientation(sides),
                    roi_sha256=checksum(roi),
                    crop_sha256=checksum(crop),
                )
        except Exception as exc:
            write_json(
                directory / "failures.json", {subject: f"{type(exc).__name__}: {exc}"}
            )
            raise
    write_json(directory / "manifest.json", rows)
    info = dict(
        dataset=dataset,
        sample=sample,
        subjects=len(checks),
        knees=len(rows),
        grades=Counter(row["kl"] for row in rows.values()),
        review_subjects=Counter(review.values()),
        padded_knees=sum(bool(row["padding_pixels"]) for row in rows.values()),
        manifest_sha256=digest(rows),
    )
    write_json(directory / "summary.json", info)
    result = validate(directory, dataset, labels, sample)
    write_json(
        directory / "verified.json", {"manifest_sha256": info["manifest_sha256"]}
    )
    return result
