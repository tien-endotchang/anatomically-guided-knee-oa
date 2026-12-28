"""Private QC v2 inputs, provenance and resumable five-fold clean inference."""
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import h5py
import numpy as np
import pydicom
import torch

from kneeoa.data.cv_protocol import digest, validate_protocol
from .models import load_ensemble, load_ours
from kneeoa.methods.ours.p0 import PRIMARY, read, sha, verify_archive
from kneeoa.methods.ours.preprocessing.patch_extraction import (
    PATCH_POINT_INDICES,
    create_patches_for_knee,
    process_xray,
)
from kneeoa.methods.tiulpin2018 import roi

from .cam import ensemble, explain
from .release import METHOD
from .fingerprint import implementation

MODELS = ("KL-only", "Joint", "Tiulpin 2018")
TASKS = ("kl", "kl_oarsi", "tiulpin")
FOLDS = range(1, 6)
SCALES = ("original", "mean", "max")


def configure(path):
    cfg = read(path)
    required = {"dicom", "points", "h5", "splits", "ours", "scheme"}
    if set(cfg) - {"selection"} != required:
        raise ValueError(f"Expected paths for {sorted(required)} and optionally selection")
    return {k: (path.parent / v).resolve(strict=k != "selection") for k, v in cfg.items()}


def protocol(cfg):
    root = cfg["splits"]
    return validate_protocol(read(root / "cv_folds.json"), read(root / "splits.json"))


def width(meta):
    return np.sqrt(10000 / (3560 * 4320)) * np.sqrt(np.prod(meta["image_shape"]))


def save_json(path, record):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def save_block(path, binding, **arrays):
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    save_json(path.with_suffix(".json"), dict(binding=binding, sha256=sha(path)))


def available(path, binding):
    marker = path.with_suffix(".json")
    if not marker.exists():
        return False
    info = read(marker)
    if info["binding"] != binding or sha(path) != info["sha256"]:
        raise ValueError(f"Changed inputs or cache: {path.name}. Use a fresh output directory.")
    return True


def verify_block(path, binding):
    if not available(path, binding):
        raise FileNotFoundError(f"Missing completed block {path.name}")
    return read(path.with_suffix(".json"))["sha256"]


def inputs_signature(cfg, cv):
    # Hash only test images and points. Store digests, never paths, in the public manifest.
    ids = cv["test_ids"]
    people = sorted({k[:-2] for k in ids})
    if len(ids) != 1794 or len(people) != 902:
        raise ValueError("Expected fixed QC v2 test cohort")
    images = [cfg["dicom"] / (pid + ".dcm") for pid in people]
    points = [cfg["points"] / (k + ".pts") for k in ids]
    with ThreadPoolExecutor(3) as pool:
        return digest(dict(protocol=digest(cv), images=list(pool.map(sha, images)),
                           points=list(pool.map(sha, points)), h5=sha(cfg["h5"]),
                           preprocessing=implementation("inputs")))


def prepare(cfg, private, cv):
    """Rebuild patches from DICOM. The H5 supplies labels and a patch consistency check."""
    key = inputs_signature(cfg, cv)
    dest = private / "inputs.npz"
    if available(dest, key):
        return key
    ids = np.array(cv["test_ids"])
    labels = dict(cv["ordered_eligible"])
    people = np.array([k[:-2] for k in ids])
    grade = np.array([labels[k] for k in ids])
    points = np.stack([roi.landmarks(cfg["points"] / (k + ".pts")) for k in ids])
    mil = np.empty((len(ids), 41, 16, 16), dtype=np.uint8)
    pair = np.empty((len(ids), 2, 128, 128), dtype=np.uint8)
    aux = np.empty((len(ids), 6), dtype=int)
    metadata = [None] * len(ids)

    def extract(pid):
        path = cfg["dicom"] / (pid + ".dcm")
        ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["PatientID", "SOPInstanceUID"])
        if str(ds.PatientID) != pid:
            raise ValueError("PatientID mismatch")
        image, geo = roi.read_xray(path)
        src = image if geo["photo"] == "MONOCHROME2" else process_xray(
            pydicom.dcmread(path).pixel_array, 5, 99, 65535)
        for i in np.flatnonzero(people == pid):
            name = str(ids[i])
            region, box = roi.extract(image, points[i], geo["spacing_mm"], name[-1])
            metadata[i] = dict(**geo, **box)
            pair[i] = roi.patch_pair(region)
            patches, order = create_patches_for_knee(
                src, points[i], PATCH_POINT_INDICES, width(geo) / 2, (16, 16), name.endswith("_L"))
            patches = np.asarray(patches, np.float32)
            row = labels_h5[name]
            if row["kl_grade"][0] != grade[i]:
                raise ValueError("KL ground truth mismatch")
            aux[i] = row["aux_feature"][0]
            np.testing.assert_array_equal(order, PATCH_POINT_INDICES)
            np.testing.assert_array_equal(order, row["patch_source_point_indices"][:])
            np.testing.assert_array_equal(patches, row["patches"][:, :, :, 0])
            mil[i] = (np.clip(patches / 65535, 0, 1) * 255).astype(np.uint8)
        return str(ds.SOPInstanceUID)

    with warnings.catch_warnings(), h5py.File(cfg["h5"], "r") as labels_h5, ThreadPoolExecutor(3) as pool:
        warnings.filterwarnings("ignore", message="Incorrect value for Specific Character Set.*")
        uids = list(pool.map(extract, sorted(set(people))))
    if len(set(uids)) != 902:
        raise ValueError("Duplicate SOPInstanceUID")
    save_block(dest, key, ids=ids, grade=grade, points=points, mil=mil, ti=pair,
               aux=aux, metadata=json.dumps(metadata))
    return key


def load_inputs(private, key):
    dest = private / "inputs.npz"
    verify_block(dest, key)
    with np.load(dest) as z:
        data = dict(z)
    data["metadata"] = json.loads(data["metadata"].item())
    data["person"] = np.array([k[:-2] for k in data["ids"]])
    return data


def model_signature(cfg, cv):
    ours = [verify_archive(cfg["ours"] / t, t, "oai") for t in PRIMARY]
    checkpoints = []
    for f in FOLDS:
        folder = cfg["scheme"] / f"fold{f}"
        meta = read(folder / "outputs/summary.json")
        for seed in (21, 42, 84):
            if sha(folder / f"seed{seed}/best.pt") != meta["checkpoints"][str(seed)]:
                raise ValueError("Scheme C checkpoint mismatch")
        checkpoints.append([meta["checkpoints"], meta["stats"]])
    return digest(dict(ours=ours, scheme=checkpoints, protocol=digest(cv)))


def clean_key(cfg, cv, private, input_key):
    return digest(dict(method=METHOD, source=implementation("clean"), input_key=input_key,
                       inputs=verify_block(private / "inputs.npz", input_key),
                       models=model_signature(cfg, cv), torch=version("torch"), inference="cpu"))


def clean_batch(cfg, cv, data, f):
    """Use the reference CPU graph and fixed batch sizes, independent of the Quantus backend."""
    n = len(data["ids"])
    result = dict(ids=data["ids"][:n])
    for task in TASKS:
        paired = task == "tiulpin"
        if paired:
            nets, (mu, sd) = load_ensemble(cfg["scheme"], cv, f, "cpu")
        else:
            net, tr = load_ours(cfg["ours"] / task / "train", cv, task, f,
                                "cpu", PRIMARY[task], "per_knee")
            mu, sd = tr.mean, tr.std
        batch = 32 if paired else 16
        x = torch.from_numpy(data["ti" if paired else "mil"][:n]).float() / 255
        logits, maps = [], []
        for u in x.split(batch):
            if paired:
                z, _, heat = ensemble(nets, (u - mu) / sd)
            else:
                out = explain(net, (u[:, :, None] - mu) / sd, return_details=True)
                z, heat = out["logits"], out["maps"]
            logits.append(z)
            maps.append(heat)
        z = torch.cat(logits)
        result[task + "_logits"] = z.numpy()
        result[task + "_target"] = z.argmax(1).numpy()
        result[task + "_map"] = torch.cat(maps).numpy()
    if not all(np.isfinite(a).all() for k, a in result.items() if k != "ids"):
        raise ValueError("Nonfinite clean outputs")
    return result


def run_clean(cfg, cv, data, private, key):
    for f in FOLDS:
        file = private / f"clean{f}.npz"
        if not available(file, [key, f]):
            save_block(file, [key, f], **clean_batch(cfg, cv, data, f))
        print(f"Clean fold {f} verified", flush=True)


def load_clean(private, key, ids):
    maps, logits = [], []
    for f in FOLDS:
        file = private / f"clean{f}.npz"
        verify_block(file, [key, f])
        with np.load(file) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            for t in TASKS:
                np.testing.assert_array_equal(z[t + "_target"], z[t + "_logits"].argmax(1))
            maps.append([z[t + "_map"] for t in TASKS])
            logits.append(np.stack([z[t + "_logits"] for t in TASKS], 1))
    return [np.stack(t, 1) for t in zip(*maps)], np.stack(logits, 1)
