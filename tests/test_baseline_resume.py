"""Exercise the baseline CLIs with injected failures, without downloading weights."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kneeoa.methods.densenet_drs import inference_k_fold as dense_predict
from kneeoa.methods.densenet_drs import train as dense
from kneeoa.methods.hcgn import inference_k_fold as hcgn_predict
from kneeoa.methods.hcgn import train_k_fold as hcgn
from test_hcgn import fake_protocol


class BaselineResume(unittest.TestCase):
    def test_training_and_cohort_recovery(self):
        for model, training, inference in (
            ("hcgn", hcgn, hcgn_predict),
            ("antonycnn", dense, dense_predict),
            ("densenet121", dense, dense_predict),
        ):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                self.exercise(Path(tmp), model, training, inference)

    def exercise(self, root, model, training, inference):
        protocol = fake_protocol()
        train = root / model / "kl/train"
        roi = root / "inputs/oai"
        roi.mkdir(parents=True)
        (roi / "summary.json").write_text("{}")
        args = ["test", "--device", "cpu", "--debug", "--skip-complete", "--workers", "0"]
        if model != "hcgn":
            args.extend(["--model", model])

        calls = []

        def fit(cache, cv, fold, identity, path, workers, device):
            calls.append(fold)
            path.mkdir()
            (path / "settings.json").write_text(json.dumps(identity))
            if calls == [1, 2]:
                raise InterruptedError
            (path / "best.pt").write_bytes(b"sample checkpoint")
            info = dict(sha256=training.file_hash(path / "best.pt"))
            (path / "complete.json").write_text(json.dumps(info))

        with (patch("sys.argv", [*args, "--roi", str(roi), "--out", str(train)]),
              patch.object(training, "load_protocol", return_value=protocol),
              patch.object(training, "record_environment"), patch.object(training, "fit", fit)):
            with self.assertRaises(InterruptedError):
                training.main()
            self.assertTrue((train / "fold1/complete.json").exists())
            self.assertFalse((train / "fold2").exists())
            self.assertTrue(list(train.glob(".partial-fold2-*/fold2/settings.json")))
            training.main()
            training.main()
            self.assertEqual(calls, [1, 2, 2, 3, 4, 5])

        output = train.parent / "oai"
        sample = dict(true_kl=np.arange(5), pred_kl=np.arange(5))
        with (patch("sys.argv", [*args, "--dataset", "oai", "--roi-root", str(roi.parent), "--runs", str(root)]),
              patch.object(inference, "record_environment"),
              patch.object(inference, "load_protocol", return_value=protocol),
              patch.object(inference, "test_dataset", return_value=[]),
              patch.object(inference, "load_checkpoint", return_value=(None, {})),
              patch.object(inference, "predict", side_effect=[sample, InterruptedError, *([sample] * 5)]) as predict):
            with self.assertRaises(InterruptedError):
                inference.main()
            self.assertFalse(output.exists())
            self.assertTrue(list(output.parent.glob(".partial-oai-*/oai/test_pred_fold1.npz")))
            inference.main()
            self.assertEqual(len(list(output.glob("test_pred_fold*.npz"))), 5)
            inference.main()
            self.assertEqual(predict.call_count, 7)
            (output / "test_pred_fold3.npz").write_bytes(b"corrupt")
            with self.assertRaises(FileExistsError):
                inference.main()
            self.assertEqual(predict.call_count, 7)
