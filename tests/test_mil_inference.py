"""Independent grading device selection, single-pass logits and checkpoint checks."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from kneeoa import reproduction
from kneeoa.methods.ours import mil_inference as mil
from kneeoa.methods.ours import p0_study as study
from test_p0_training import fixture


class MILInference(unittest.TestCase):
    def test_device_selection(self):
        parser = argparse.ArgumentParser()
        mil.add_device(parser)
        self.assertEqual(parser.parse_args([]).mil_inference_device, "auto")
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(mil.resolve("auto"), "cpu")
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                mil.resolve("cuda")
        with patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(mil.resolve("auto"), "cuda")
            self.assertEqual(mil.resolve("cuda"), "cuda")
            self.assertEqual(mil.resolve("cpu"), "cpu")
        with self.assertRaises(ValueError):
            mil.resolve("mps")

    def test_launcher_device_is_independent_of_quantus(self):
        cfg = dict(images="images", points="points")
        with patch.object(reproduction, "launch") as launch:
            for stage in ("p0", "ensemble", "grid", "quantus", "most-ours"):
                reproduction.stage(stage, cfg, Path("run"), "mps", mil_device="cuda", verify_full=True)
                args = launch.call_args.args
                if stage in ("p0", "ensemble", "grid"):
                    self.assertEqual(args[args.index("--mil-inference-device") + 1], "cuda")
                    self.assertNotIn("mps", args)
                else:
                    self.assertNotIn("--mil-inference-device", args)
                self.assertEqual("--verify-full" in args, stage in ("p0", "most-ours"))

    def test_reject_changed_device_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            cfg.write_text(json.dumps({k: k for k in reproduction.REQUIRED | set(reproduction.H5)}))
            args = ["--config", str(cfg), "--out", str(root / "run")]
            with (patch("kneeoa.preflight.inputs", return_value={}),
                  patch.object(reproduction, "launch") as launch,
                  patch.dict(reproduction.os.environ), patch.object(reproduction.os, "umask"),
                  patch.object(torch.cuda, "is_available", return_value=True),
                  patch.object(torch.cuda, "device_count", return_value=1),
                  patch.object(torch.cuda, "get_device_name", return_value="mock GPU")):
                with patch("sys.argv", ["job", "p0", *args, "--verify-full"]):
                    reproduction.main()
                    self.assertEqual(launch.call_args.args[-3:], ("--mil-inference-device", "cuda", "--verify-full"))
                with patch("sys.argv", ["job", "ensemble", *args, "--mil-inference-device", "cpu"]):
                    with self.assertRaisesRegex(ValueError, "mil-device.json"):
                        reproduction.main()
                self.assertEqual(launch.call_count, 1)

    def test_pilot_and_full_replay_detect_raw_drift_even_when_probabilities_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cv = fixture(root)
            ids = cv["pool_ids"]
            plan = study.plans()[0]
            calls = []

            def forward(bags):
                calls.append(len(bags))
                return (torch.zeros(len(bags), 5),)

            logits = torch.zeros(len(ids), 5)
            logits[-1] += 1
            rows = dict(prob_kl=logits.softmax(1).numpy(), pred_kl=np.zeros(len(ids), dtype=int))
            args = (root, plan, cv, "oai", root / "fixture.h5", ids, "cpu", root)
            with (patch.object(study, "selected_model", return_value=(forward, None)),
                  patch.object(mil, "load", return_value=(rows, {"kl": logits}))):
                study.replay(*args, full=False)
                self.assertEqual(calls, [16] * 5)
                with self.assertRaisesRegex(ValueError, "MIL replay.*changed=0"):
                    study.replay(*args, full=True)

    def test_reject_missing_head_bad_order_and_changed_prediction(self):
        rows = dict(ids=np.array(["a", "b"]), true_kl=np.array([0, 1]),
                    prob_kl=np.full((2, 5), 0.2), pred_kl=np.zeros(2, dtype=int))
        logits = {"kl": torch.zeros(2, 5)}
        mil.check(rows, logits, ("kl",))
        with self.assertRaisesRegex(ValueError, "heads"):
            mil.check(rows, logits, ("kl", "jsnl"))
        with self.assertRaisesRegex(ValueError, "disagree"):
            mil.check(dict(rows, pred_kl=np.ones(2)), logits, ("kl",))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "test_pred_fold1.npz", **rows)
            (root / "mil_logits").mkdir()
            np.savez(root / "mil_logits/fold1.npz", ids=rows["ids"][::-1], kl=logits["kl"].numpy())
            with self.assertRaisesRegex(ValueError, "logit order"):
                mil.load(root, "kl", 1, rows["ids"])
