"""Read only the OAI headers needed by the full study before training."""

import warnings
from collections import Counter

import numpy as np
import pydicom

BASELINE_TAGS = (
    "Rows", "Columns", "SamplesPerPixel", "NumberOfFrames", "PhotometricInterpretation",
    "ImagerPixelSpacing", "PixelSpacing",
)
TEST_TAGS = BASELINE_TAGS + ("PatientID", "SOPInstanceUID")


def spacing(ds):
    """Match the first valid pair in the baseline ROI readers, before testing isotropy."""
    for tag in ("ImagerPixelSpacing", "PixelSpacing"):
        try:
            pair = np.asarray(ds.get(tag), dtype=float)
        except (TypeError, ValueError):
            # Some OAI images store both values in a single space-delimited string.
            continue
        if pair.shape == (2,) and np.isfinite(pair).all() and (pair > 0).all():
            return tag, pair
    return None, None


def _read(path, test):
    tags = TEST_TAGS if test else BASELINE_TAGS
    ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=list(tags))
    single = (
        ds.get("Rows", 0) > 0 and ds.get("Columns", 0) > 0
        and ds.get("SamplesPerPixel") == 1 and ds.get("NumberOfFrames", 1) == 1
    )
    photo = ds.get("PhotometricInterpretation")
    tag, pair = spacing(ds)
    patient = str(ds.get("PatientID", "")) if test else None
    uid = str(ds.get("SOPInstanceUID") or "").strip() if test else None
    return single, photo, tag, pair, patient, uid


def check_headers(images, people, test_people):
    """Count failures per bilateral image without logging participant IDs or UIDs."""
    if not test_people or not test_people <= people:
        raise ValueError("Expected OAI test participants in the image inventory")
    errors = Counter()
    counts = Counter()
    uids = set()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Incorrect value for Specific Character Set.*")
        # pydicom can otherwise print a malformed UID verbatim in a warning.
        warnings.filterwarnings("ignore", message="Invalid value for VR UI:.*")
        for pid in sorted(people):
            test = pid in test_people
            try:
                single, photo, tag, pair, patient, uid = _read(images / (pid + ".dcm"), test)
            except (OSError, EOFError, pydicom.errors.InvalidDicomError, TypeError, ValueError):
                errors["unreadable DICOM header"] += 1
                continue
            if not single:
                errors["invalid single-frame grayscale dimensions"] += 1
            if photo not in ("MONOCHROME1", "MONOCHROME2"):
                errors["invalid PhotometricInterpretation"] += 1
            elif test:
                counts[photo] += 1
            if tag is None:
                errors["missing valid pixel spacing"] += 1
            elif test:
                counts[tag] += 1
                if pair[0] != pair[1]:
                    errors["non-isotropic test spacing"] += 1
            if not test:
                continue
            if patient != pid:
                errors["test PatientID mismatch"] += 1
            if not uid:
                errors["missing test SOPInstanceUID"] += 1
            elif uid in uids:
                errors["duplicate test SOPInstanceUID"] += 1
            else:
                uids.add(uid)
    if errors:
        details = ", ".join(f"{reason} ({n})" for reason, n in sorted(errors.items()))
        raise ValueError(f"OAI DICOM header checks failed. Check the original radiographs. {details}")
    print(f"Verified OAI DICOM headers for {len(people):,} baseline radiographs", flush=True)
    print(
        f"Attribution: {len(test_people):,} matching PatientIDs, {len(uids):,} unique SOPInstanceUIDs, "
        f"isotropic spacing (ImagerPixelSpacing {counts['ImagerPixelSpacing']}, "
        f"PixelSpacing fallback {counts['PixelSpacing']}), "
        f"MONOCHROME1 {counts['MONOCHROME1']}, MONOCHROME2 {counts['MONOCHROME2']}",
        flush=True,
    )
