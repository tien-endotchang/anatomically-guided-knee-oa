"""Recovery boundaries for independent runs. No licensed data or GPU required."""

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from kneeoa import reproduction
from kneeoa.methods.ours import ablation_loss_weight, p0_study, resume, train_k_fold
from kneeoa.methods.ours.p0 import read, sha
from kneeoa.methods.ours.p0_fit import rng_snapshot
from test_p0_training import fixture


class Resume(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name).resolve()

    def test_rescheduled_card_and_legacy_identity(self):
        stamp = dict(gpu="example", torch="2", cuda="12", revision="same", h5_sha256="h5",
                     plans=["plan"], protocol="split")
        props = SimpleNamespace(uuid="first")
        with patch.object(torch.cuda, "get_device_properties", return_value=props):
            original, uuid = resume.bind_training(self.root, stamp)
            self.assertEqual(uuid, "first")
            self.assertNotIn("gpu_uuid", original)
            tmp = self.root / "tmp"
            tmp.mkdir()
            (tmp / "rng_fold1.pt").write_bytes(b"saved")
            resume.finish_fold(tmp, self.root / "fold1", "same", uuid)
            props.uuid = "second"
            self.assertEqual(resume.bind_training(self.root, stamp), (original, "second"))
            records = sorted((self.root / "training_devices").glob("*.json"))
            self.assertEqual([read(p)["gpu_uuid"] for p in records], ["first", "second"])
            self.assertEqual(read(records[1])["previous_gpu_uuid"], "first")
            self.assertEqual(resume.verify(self.root / "fold1", "same")["gpu_uuid"], "first")
            for key in stamp:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity.json"):
                    resume.bind_training(self.root, dict(stamp, **{key: "different"}))

            old = self.root / "legacy"
            old.mkdir()
            identity = dict(stamp, gpu_uuid="old")
            path = old / "identity.json"
            path.write_text(json.dumps(identity))
            before = sha(path)
            self.assertEqual(resume.bind_training(old, stamp), (identity, "second"))
            self.assertEqual(sha(path), before)
            with self.assertRaises(ValueError):
                resume.bind_training(old, dict(stamp, gpu="other"))

    def test_p0_reassignment_keeps_the_original_fold_device(self):
        # Exercise real identity checks, manifests and RNG restoration with a fake trainer.
        props = SimpleNamespace(uuid="card-a")
        h5 = self.root / "input.h5"
        h5.write_bytes(b"fixture")
        plan = p0_study.plans()[0]
        jobs = [(plan, [{} for _ in range(5)])]
        calls = []

        def fit(tmp, protocol, settings, config, fold, weights):
            calls.append(fold)
            if fold == 2 and props.uuid == "card-a":
                raise InterruptedError
            torch.save(rng_snapshot(False), tmp / f"rng_fold{fold}.pt")
            (tmp / f"summary_fold{fold}.json").write_text(json.dumps({"fold": fold}))

        def run():
            p0_study.execute(self.root, h5, {}, jobs, "fixed")

        with (patch.object(p0_study, "require_training_gpu"),
              patch.object(p0_study, "check_device_forward"),
              patch.object(p0_study, "train_fold", fit), patch.object(p0_study, "publish"),
              patch.object(torch.cuda, "get_device_properties", return_value=props),
              patch.object(torch.cuda, "get_device_name", return_value="A") as name):
            with self.assertRaises(InterruptedError):
                run()
            props.uuid = "card-b"
            name.return_value = "B"
            with self.assertRaisesRegex(ValueError, "identity.json"):
                run()
            name.return_value = "A"
            run()
        self.assertEqual(calls, [1, 2, 2, 3, 4, 5])
        root = p0_study.directory(self.root, plan).parent
        devices = [read(root / f"fold{i}/verified.json")["gpu_uuid"] for i in range(1, 6)]
        self.assertEqual(devices, ["card-a", *["card-b"] * 4])

    def test_fail_before_device_binding_then_retry(self):
        config = self.root / "config.json"
        config.write_text(json.dumps({k: k for k in reproduction.REQUIRED | set(reproduction.H5)}))
        out = self.root / "job"
        args = ["--config", str(config), "--out", str(out)]
        with (patch.dict(os.environ), patch("os.umask"), patch("kneeoa.preflight.require_sources"),
              patch("kneeoa.preflight.inputs", return_value={}),
              patch.object(reproduction, "launch") as launch,
              patch.object(torch.cuda, "get_device_name", return_value="mock GPU")):
            for n in (0, 2):
                with (patch.object(torch.cuda, "device_count", return_value=n),
                      patch.object(torch.cuda, "is_available", return_value=n > 0)):
                    for step in ("all", "p0", "ensemble", "grid", "loss"):
                        with patch("sys.argv", ["job", step, *args]), self.assertRaisesRegex(
                            RuntimeError, "one visible CUDA"
                        ):
                            reproduction.main()
            launch.assert_not_called()
            self.assertFalse(out.exists())
            with (patch.object(torch.cuda, "device_count", return_value=1),
                  patch.object(torch.cuda, "is_available", return_value=True),
                  patch("sys.argv", ["job", "p0", *args])):
                reproduction.main()
            self.assertEqual(read(out / "mil-device.json")["device"], "cuda")
            launch.assert_called_once()

    def test_no_gaps_or_damaged_rng(self):
        folder = self.root / "fold2"
        folder.mkdir()
        with self.assertRaisesRegex(ValueError, "Missing earlier"):
            resume.check_prefix(self.root, 5)
        path = folder / "rng_fold2.pt"
        path.write_bytes(b"valid")
        (folder / "verified.json").write_text(json.dumps(
            dict(spec="ok", files={path.name: sha(path)})))
        path.write_bytes(b"corrupt")
        with patch.object(torch, "load") as load, self.assertRaisesRegex(ValueError, "integrity"):
            resume.restore_fold(folder, "ok", 2)
        load.assert_not_called()

    def compare_training(self, a, b):
        inventory = read(a / "completed.json")
        self.assertEqual(set(inventory), set(read(b / "completed.json")))
        for name in inventory:
            if name == "config.json":
                continue  # Output paths differ.
            if name.endswith(".pth"):
                x, y = (torch.load(d / name, weights_only=True, map_location="cpu") for d in (a, b))
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            else:
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes(), name)

    def test_loss_fold_restart_matches_uninterrupted_training(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        fixture(self.root)
        a, b = (self.root / d / "weight_0.5" for d in ("continuous", "interrupted"))
        args = SimpleNamespace(epochs=2, device="cpu", h5=str(self.root / "fixture.h5"),
                               smoke_dir=str(self.root))
        train = ablation_loss_weight.train
        train(0.5, a, args)
        save = train_k_fold.save_best_model

        def interrupt(*params, **kwargs):
            if params[5] == 2:  # After the first epoch of fold 3.
                raise InterruptedError
            return save(*params, **kwargs)

        with patch.object(train_k_fold, "save_best_model", interrupt), self.assertRaises(InterruptedError):
            train(0.5, b, args)
        self.assertFalse(b.exists())
        state = b.parent / ".resume-weight_0.5"
        self.assertEqual(len(list(state.glob("fold*/verified.json"))), 2)
        self.assertTrue(list(state.glob(".partial-fold3-*/history_fold3.jsonl")))
        with self.assertRaisesRegex(ValueError, "identity.json"):
            train(0.2, b, args)
        with patch.object(train_k_fold, "fit_fold", wraps=train_k_fold.fit_fold) as fit:
            train(0.5, b, args)
            train(0.5, b, args)
            self.assertEqual([c.args[-1] for c in fit.call_args_list], [2, 3, 4])
        self.compare_training(a, b)
        self.assertFalse(list(b.glob("rng*")))
        (b / "history_fold2.jsonl").write_text("changed")
        with self.assertRaises(FileExistsError):
            train(0.5, b, args)

    def test_p0_fold_restart_matches_uninterrupted_training(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cv = fixture(self.root)
        h5 = self.root / "fixture.h5"
        plan = p0_study.plans()[0]
        jobs = p0_study.prepare(h5, cv, [plan], smoke=True)
        a, b = (self.root / d for d in ("continuous", "interrupted"))
        a.mkdir()
        b.mkdir()
        p0_study.execute(a, h5, cv, jobs, "fixture", True)
        fit = p0_study.train_fold

        def interrupt(tmp, protocol, plan, config, fold, weights):
            if fold == 4:
                random.random()
                np.random.rand()
                torch.rand(7)
                raise InterruptedError
            fit(tmp, protocol, plan, config, fold, weights)

        with patch.object(p0_study, "train_fold", interrupt), self.assertRaises(InterruptedError):
            p0_study.execute(b, h5, cv, jobs, "fixture", True)
        with patch.object(p0_study, "train_fold", wraps=fit) as retrain:
            p0_study.execute(b, h5, cv, jobs, "fixture", True)
            self.assertEqual([c.args[4] for c in retrain.call_args_list], [4, 5])
        self.compare_training(p0_study.directory(a, plan), p0_study.directory(b, plan))
        root = p0_study.directory(b, plan).parent
        (root / "fold5").rename(root / "missing")
        with patch.object(p0_study, "train_fold") as fit, self.assertRaisesRegex(
            ValueError, "Missing source fold"
        ):
            p0_study.execute(b, h5, cv, jobs, "fixture", True)
        fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
