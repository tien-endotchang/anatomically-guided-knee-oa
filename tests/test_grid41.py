import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid,
)
from test_p0_training import fixture

from kneeoa import preflight
from kneeoa.methods.ours import grid41 as g
from kneeoa.methods.ours.dataset import check_h5
from kneeoa.methods.ours.grid_study import run
from kneeoa.methods.ours.p0 import read, sha


def points(left=False):
    p = np.zeros((74, 2)) + [160, 150]
    p[[12, 24, 47, 63]] = [[80, 130], [240, 130], [80, 170], [240, 170]]
    if left:
        p[:, 0] = 640 - p[:, 0]
    return p


def synthetic(root):
    protocol = fixture(root)
    src = root / "fixture.h5"
    images = root / "images"
    images.mkdir()
    pts = [points(True), points()]
    with h5py.File(src, "r+") as f:
        for i, pid in enumerate(f["patient_ids_order"].asstr()[:]):
            path = images / (pid + ".dcm")
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
            ds.PatientID = pid
            ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            ds.PixelSpacing = [0.2, 0.2]
            ds.Rows, ds.Columns = 300, 640
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsStored = ds.BitsAllocated = 16
            ds.HighBit = 15
            ds.PixelRepresentation = 0
            raw = np.random.default_rng(i).integers(0, 4096, (300, 640), dtype=np.uint16)
            ds.PixelData = raw.tobytes()
            ds.save_as(path, enforce_file_format=True)
            with (images / (pid + ".pts")).open("w") as stream:
                np.savetxt(stream, np.vstack(pts), header="{", footer="}", comments="")
            for side, p in zip("LR", pts):
                knee = f[pid + "_" + side]
                knee["patch_source_point_indices"] = g.PATCH_POINT_INDICES
                _, half = g.geometry(p, side, raw.shape)
                old, _ = g.create_patches_for_knee(
                    g.process_xray(raw, 5, 99, 65535),
                    p,
                    g.PATCH_POINT_INDICES,
                    half,
                    (16, 16),
                    side == "L",
                )
                del knee["patches"]
                knee["patches"] = np.array(old, dtype="f")[..., None]
    return protocol, src, images


class TestGrid(unittest.TestCase):
    def test_full_inputs_check_includes_development_images_and_landmarks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cv, _, images = synthetic(root)
            config = dict(images=images, points=images)
            pid = cv["pool_ids"][0][:-2]
            image = images / (pid + ".dcm")
            with patch.object(preflight, "load_protocol", return_value=cv):
                preflight.oai_sources(config, full=True)
                moved = image.rename(root / image.name)
                preflight.oai_sources(config, full=False)
                with self.assertRaisesRegex(ValueError, "Missing OAI images for 1 of 14"):
                    preflight.inputs(config, {}, full=True)
                moved.rename(image)
                nested = images / "duplicate"
                nested.mkdir()
                duplicate = nested / image.name
                duplicate.touch()
                with self.assertRaisesRegex(ValueError, "expected one DICOM"):
                    preflight.oai_sources(config, full=True)
                duplicate.unlink()
                (images / (pid + ".pts")).write_text("{\n0 0\n}")
                with self.assertRaisesRegex(ValueError, "148 finite"):
                    preflight.oai_sources(config, full=True)

    def test_bad_replay_does_not_publish_grid_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cv, src, images = synthetic(root)
            out = root / "run"
            out.mkdir()
            with h5py.File(src, "r+") as f:
                f[cv["pool_ids"][0]]["patches"][0] = 0
            with self.assertRaisesRegex(RuntimeError, "anatomical replay failed"):
                run(out, src, images, images, "synthetic", smoke_dir=root, check=True)
            self.assertFalse((out / "cache").exists())

    def test_layout(self):
        expected = [
            [160 + 20 * i, 150 + 20 * j]
            for j in range(-2, 3)
            for i in range(-4, 5)
            if abs(i) + abs(j) < 6
        ]
        p = points()
        np.testing.assert_array_equal(g.centers(p, "R"), expected)
        left = g.centers(points(True), "L")
        left[:, 0] = 640 - left[:, 0]
        np.testing.assert_array_equal(left, expected)
        p[63] += [0, 16]
        grid = g.centers(p, "R")
        np.testing.assert_allclose(grid[20], [160, 154])
        np.testing.assert_allclose(grid[21] - grid[20], [20, 2])
        np.testing.assert_allclose(grid[29] - grid[20], [-2, 20])
        p[63] = p[47]
        with self.assertRaises(ValueError):
            g.centers(p, "R")
        with self.assertRaises(ValueError):
            g.geometry(points(), "R", (300, 200))

    def test_replay_required(self):
        with self.assertRaisesRegex(AssertionError, "replay"):
            g.crops(np.ones((300, 640)), points(), "R", np.zeros((41, 16, 16, 1)))

    def test_two_tasks_end_to_end(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cv, src, images = synthetic(root)
            out = root / "run"
            out.mkdir()

            def launch(check=False):
                run(out, src, images, images, "synthetic", smoke_dir=root, check=check)

            with patch("kneeoa.methods.ours.p0_study.execute") as train:
                launch(True)
                train.assert_not_called()
            cache = out / "cache/grid.h5"
            with self.assertRaises(ValueError):
                check_h5(cache, "kl", smoke_dir=root)
            self.assertFalse((out / "identity.json").exists())
            with patch.object(g, "build", side_effect=AssertionError("unexpected second extraction")):
                launch(True)
                launch()
            from kneeoa.methods.ours import p0_study

            with self.assertRaises(ValueError):
                p0_study.verify_training(out, p0_study.plans()[0], cv, True)
            self.assertEqual(read(out / "grid_complete.json")["folds"], 10)
            self.assertEqual(len((out / "oai_summary.csv").read_text().splitlines()), 9)
            for task, choice in [("kl", "kl"), ("kl_oarsi", "avg")]:
                base = out / f"P0_{task}_s42/attempt_01/ours" / task
                cfg = read(base / "train/config.json")
                self.assertEqual((cfg["selection"], cfg["inference_bn"]), (choice, "per_knee"))
                for i in range(1, 6):
                    with np.load(base / f"oai/test_pred_fold{i}.npz") as z:
                        self.assertEqual(z["ids"].tolist(), cv["test_ids"])
                        self.assertEqual("prob_jsnl" in z, task == "kl_oarsi")
                        np.testing.assert_allclose(z["prob_kl"].sum(1), 1, atol=1e-6)
            before = sha(out / "oai_summary.csv")
            launch()
            self.assertEqual(sha(out / "oai_summary.csv"), before)
            with cache.open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "cache"):
                launch()
