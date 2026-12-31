"""Independent MOST exports. The paper modes have separate tests in test_most_oarsi."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from kneeoa import reproduction
from kneeoa.evaluation import most_export as export
from kneeoa.evaluation import most_joint as joint
from kneeoa.evaluation.most_oarsi import HEADS, arrays, validate
from kneeoa.methods.ours.p0 import read
from kneeoa.methods.tiulpin2020 import study
from kneeoa.methods.tiulpin2020.model import predictions
from kneeoa.numerics import oarsi
from kneeoa.numerics.bundle import Bundle


class JointExport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = np.array(["a_L", "a_R", "b_L", "b_R", "c_R", "d_L"])
        self.labels = {
            h: np.array([0, 1, 2, 3, 4, 0] if h == "kl" else [0, 1, 2, 3, -999, 1]) for h in HEADS
        }
        self.keys = dict(zip(self.ids, np.column_stack(list(self.labels.values())), strict=True))
        g = torch.Generator().manual_seed(87)
        self.members = {
            k: {h: torch.randn(6, 5 if h == "kl" else 4, generator=g) for h in reversed(HEADS)}
            for k in (*joint.SEEDS, *joint.BACKBONES)
        }
        self.target = {"ours": self.root / "most-ours", "tiulpin2020": self.root / "most-t20"}
        self.config = dict(
            models={},
            most=self.root / "h5",
            most_labels=self.root / "csv",
            most_cache=self.root / "cache",
            most_oarsi=self.target,
            most_seeds=self.target["ours"],
            ours_ensemble=self.root / "ensemble",
        )
        for k in ("most", "most_labels"):
            self.config[k].write_bytes(b"synthetic")

    def standard(self, dest, z, fold, ensemble=False):
        rows = study.arrays(self.ids, self.keys, "most", z)
        if ensemble:
            rows["logits_kl"] = z["kl"].numpy()
        study.publish(dest / f"test_pred_fold{fold}.npz", rows)
        return rows

    def prepare(self, model):
        ours = model == "ours"
        keys = joint.SEEDS if ours else joint.BACKBONES
        root = self.config["models"][model + "/kl_oarsi"] = self.root / model
        dirs = {k: root / "most" if k == "s42" else self.root / k / "most" for k in keys}
        for k, d in dirs.items():
            rows = []
            for f in joint.FOLDS:
                z = self.members[k]
                data = self.standard(d, z, f)
                rows.append(joint.save(d, f, data, z, dict(checkpoint=k, normalization=str(f))))
            checksum = joint.finish(d, k, "protocol", "image", "cpu", rows)
            study.publish(d / "metrics.json", dict(joint_logits=checksum))
        for f in joint.FOLDS:
            if ours:
                d = self.config["ours_ensemble"]
                self.standard(d / "seed42/ours/kl_oarsi/most", self.members["s42"], f, True)
                self.standard(
                    d / "ensemble/ours/kl_oarsi/most",
                    {"kl": sum(self.members[k]["kl"] for k in keys)},
                    f,
                    True,
                )
            else:
                rows = study.arrays(self.ids, self.keys, "most", *(self.members[k] for k in keys))
                study.publish(root / f"most/test_pred_fold{f}.npz", rows)
        return dirs

    def test_two_stages_and_five_configurations(self):
        def checkpoint(cfg, k, f, ids, labels, device):
            def predict(keys, batch):
                idx = np.searchsorted(ids, keys)
                calls.append((k, f, batch, len(keys)))
                return predictions({h: z[idx] for h, z in self.members[k].items()})

            return predict

        for model in self.target:
            calls = []
            dirs = self.prepare(model)
            with (
                patch.object(export.original, "cohort", return_value=(self.ids, self.labels)),
                patch.object(export.original, "check_cache"),
                patch.object(export, "sources", return_value=dirs),
                patch.object(export, "checkpoint", side_effect=checkpoint),
            ):
                export.export(self.config, model)
                info = read(self.target[model] / "run.json")
                self.assertEqual(len(calls), len(dirs) * 5 * 2)
                self.assertTrue(all(n == 5 for _, _, _, n in calls))
                self.assertEqual({batch for _, _, batch, _ in calls}, {1, 16})
                with self.assertRaises(FileExistsError):
                    export.export(self.config, model)
                for extra in (
                    {"mode": "local descriptive comparison"},
                    {"paper_members": "paper"},
                    {"format": None},
                    {"full": True},
                ):
                    with self.assertRaises(ValueError):
                        export.validate_run(self.config, model, dict(info, **extra))
                info["folds"][0]["checkpoint_checks"] = {}
                with self.assertRaises(ValueError):
                    export.validate_run(self.config, model, info)
        truth = {k: v for k, v in self.labels.items() if k != "kl"}
        out = Bundle(self.root, "oarsi")
        fits = [oarsi.most(self.config, out, self.ids, truth, f) for f in joint.FOLDS]
        rows, _ = oarsi.summarize("most", truth, fits)
        self.assertEqual(len(rows), 30)
        self.assertTrue(all(r["n"] == 5 for r in rows))
        for h in truth:
            total = sum(self.members[s][h] for s in joint.SEEDS)
            np.testing.assert_array_equal(fits[0][h, "kl_oarsi_ensemble"], total.argmax(1))
            mean = sum(self.members[k][h] for k in joint.BACKBONES) / 2
            with np.load(self.target["tiulpin2020"] / "test_pred_fold1.npz") as archive:
                np.testing.assert_array_equal(archive["prob_" + h], mean.softmax(1))
                np.testing.assert_array_equal(archive["true_" + h], truth[h])

    def test_integrity_gate(self):
        d = self.prepare("ours")["s21"]
        src = [dict(checkpoint="s21", normalization=str(f)) for f in joint.FOLDS]
        joint.verify(d, "s21", "protocol", "image", src)
        for name, key, origins in (
            ("s42", "image", src),
            ("s21", "changed", src),
            ("s21", "image", src[::-1]),
        ):
            with self.assertRaises(ValueError):
                joint.verify(d, name, "protocol", key, origins)
        with self.assertRaisesRegex(ValueError, "order"):
            joint.load(d, 1, self.ids[::-1], self.labels["kl"])
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            joint.load(d, 1, self.ids, self.labels["kl"][::-1])
        (d / "joint_logits/fold1.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed"):
            joint.verify(d, "s21", "protocol", "image", src)

    def test_invalid_outputs_and_independent_verification(self):
        z = self.members["s42"]
        probs = predictions(z)
        saved = arrays(self.ids, self.labels, probs)
        with self.assertRaises(ValueError):
            validate(saved, self.ids, {**self.labels, "jsnm": np.zeros(6)})
        for bad in (dict(z, kl=z["kl"] * float("nan")), {"kl": z["kl"]}):
            with self.assertRaises(ValueError):
                joint.check_logits(self.ids, bad)
        for prob in (np.roll(saved["prob_kl"], 1, axis=1), saved["prob_kl"] + 2e-5):
            with self.assertRaises(ValueError):
                joint.check_kl(self.ids, self.labels["kl"], z["kl"], dict(saved, prob_kl=prob))
        idx = [0, 1]

        def predict(keys, batch):
            return {k: p[: len(keys)] for k, p in probs.items()}

        self.assertEqual(export.audit(predict, self.ids, idx, probs, 16, True)["full_max"], 0)

        def changed(keys, batch):
            output = predict(keys, batch)
            if batch == 1:
                output["osfl"] = output["osfl"].roll(1, 1)
            return output

        with self.assertRaisesRegex(ValueError, "batch 16 vs 1"):
            export.audit(changed, self.ids, idx, probs, 16, False)

    def test_failed_export_never_publishes(self):
        with (
            patch.object(export.original, "cohort", return_value=(self.ids, self.labels)),
            patch.object(export, "sources", return_value=self.prepare("ours")),
            patch.object(export, "checkpoint", side_effect=ValueError("failed")),
        ):
            with self.assertRaisesRegex(ValueError, "s21 fold=1"):
                export.export(self.config, "ours")
        self.assertFalse(self.target["ours"].exists())

    def test_device_and_full_replay_routes(self):
        with patch.object(reproduction, "launch") as launch:
            reproduction.stage("most-ours", {}, self.root, "mps", verify_full=True)
            launch.assert_called_once_with(
                "evaluation.most_export", "ours", "--config", self.root / "inputs.json", "--verify-full"
            )
            reproduction.stage("most-t20", {}, self.root, "cpu")
            self.assertNotIn("--device", launch.call_args.args)
            reproduction.stage("quantus", {}, self.root, "cuda")
            self.assertIn("cuda", launch.call_args.args)

    def test_tiulpin_study_through_full_verification(self):
        """Exercise CUDA routing on CPU with fake training, hardware and six synthetic knees."""
        from kneeoa.methods.tiulpin2020 import experiment, verify

        def train(folder, name, *args):
            folder.mkdir(parents=True)
            (folder / "best.pt").write_bytes((name + folder.name).encode())
            record = dict(
                sha256=joint.sha(folder / "best.pt"),
                epoch=1,
                parameters=2,
                history=[],
                identity=dict(stats=[1, 2], config=name),
            )
            (folder / "training.json").write_text(json.dumps(record))
            return record

        def infer(folder, record, directory, keys, labels, device, workers, *, batch_size=None):
            self.assertEqual(device, "cuda")
            k = record["identity"]["config"]
            z = self.members[k] if k != "kl" else {"kl": self.members["s42"]["kl"]}
            return {h: x[np.searchsorted(self.ids, keys)] for h, x in z.items()}

        proto = {"test_ids": self.ids, "folds": [{"train": [], "val": []}] * 5}
        labels = {"most": self.keys, "oai": self.keys}
        root = self.root / "t20"
        cfg = self.config
        cfg["models"].update({k: root / k for k in joint.BACKBONES})
        cfg["models"]["tiulpin2020/kl_oarsi"] = root / "kl_oarsi"
        study.publish(cfg["most_cache"] / "summary.json", {"manifest_sha256": "cache"})
        with (
            patch.object(study, "train", side_effect=train),
            patch.object(study, "statistics", return_value=[1, 2]),
            patch.object(study, "infer", side_effect=infer) as forward,
            patch.object(torch.cuda, "get_device_name", return_value="synthetic"),
            patch("kneeoa.evaluation.predictions.verify"),
        ):
            records = [
                study.run_fold(root, self.root, labels, proto, f, None, "cuda", 0) for f in joint.FOLDS
            ]
            self.assertEqual(forward.call_count, 30)
            self.assertTrue(all(set(r["joint_exports"]) == set(joint.BACKBONES) for r in records))
            study.finish(root, records, "cache", "cuda")
        self.assertFalse((root / "kl/most/joint_logits").exists())
        study.publish(
            root / "environment.json",
            dict(
                joint_format=joint.FORMAT,
                inputs={"most": "cache"},
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                gpu="synthetic",
            ),
        )
        hashes = [{k: v["sha256"] for k, v in r["models"].items()} for r in records]
        with (
            patch.object(export, "load_protocol", return_value=proto),
            patch.object(verify, "verify_checkpoints", return_value=hashes),
            patch.object(export.original, "cohort", return_value=(self.ids, self.labels)),
            patch.object(export.original, "check_cache"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
            patch.object(torch.cuda, "get_device_name", return_value="synthetic"),
            torch.backends.cudnn.flags(benchmark=False, deterministic=True),
            patch.object(experiment, "infer", side_effect=infer) as verify_infer,
        ):
            with self.assertRaisesRegex(ValueError, "matching MOST cache"):
                export.verify_t20(root, "wrong")
            export.export(cfg, "tiulpin2020", full=True)
            self.assertEqual(verify_infer.call_count, 30)
            self.assertEqual({c.kwargs["batch_size"] for c in verify_infer.call_args_list}, {1, 16, 32})
            info = read(self.target["tiulpin2020"] / "run.json")
            self.assertTrue(info["full"])
            for row in info["folds"]:
                self.assertEqual(row["checkpoint_checks"]["joint_b"]["full_max"], 0.0)
            (root / "joint_a/train/fold3/best.pt").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                export.validate_run(cfg, "tiulpin2020", info)
