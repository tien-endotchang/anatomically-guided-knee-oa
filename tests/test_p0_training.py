"""Small, deterministic CPU checks of the P0 workflow without study files."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

from kneeoa.data.generate_cv_folds import generate_protocol
from kneeoa.data.cv_protocol import digest
from kneeoa.methods.ours import p0_study as study


def fixture(root):
    rng = np.random.default_rng(19)
    patients = [f"fake{i:03}" for i in range(14)]
    ids = [k + s for k in patients for s in ("_L", "_R")]
    h5 = root / "fixture.h5"
    with h5py.File(h5, "w") as f:
        f["patient_ids_order"] = patients
        for i, k in enumerate(ids):
            knee = f.create_group(k)
            knee["kl_grade"] = [i % 5]
            knee["aux_feature"] = [[(i + h) % 4 if i != 0 or h else -999 for h in range(6)]]
            knee["patches"] = rng.integers(0, 65535, (41, 16, 16, 1), dtype=np.uint16)
    reference = root / "splits.json"
    reference.write_text(json.dumps(dict(train=ids[:18], val=ids[18:22], test=ids[22:])))
    cv = generate_protocol(h5, reference, excluded_ids=[])
    cv["purpose"] = "smoke14"
    (root / "cv_folds.json").write_text(json.dumps(cv))
    return cv


class P0Training(unittest.TestCase):
    def test_pinned_templates_need_no_historical_directories(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, "ROOT", Path(tmp)):
            target = Path(tmp) / "experiments/p0"
            target.mkdir(parents=True)
            source = Path(__file__).resolve().parents[1] / "experiments/p0"
            for task in study.TASKS:
                name = f"{task}.json"
                (target / name).write_bytes((source / name).read_bytes())
            for plan in study.plans():
                self.assertEqual(digest(plan), study.PLANS[plan["task"]])
                self.assertFalse((Path(tmp) / plan["source_config"]).exists())
                path = target / (plan["task"] + ".json")
                for field, value in [("state", "completed"), ("training_commit", "new"), ("seed", 21)]:
                    with self.subTest(task=plan["task"], field=field):
                        path.write_text(json.dumps(dict(plan, **{field: value})))
                        with self.assertRaisesRegex(ValueError, "P0 settings changed"):
                            study.plans()
                path.write_bytes((source / path.name).read_bytes())

    def test_selection_and_resumption(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cv = fixture(root)
            out = root / "run"
            out.mkdir()
            h5 = root / "fixture.h5"
            plans = study.plans()
            self.assertEqual(
                [(p["task"], p["seed"], p["selection"]) for p in plans],
                [("kl", 42, "kl"), ("kl_oarsi", 42, "avg")],
            )
            jobs = study.prepare(h5, cv, plans, True)
            study.execute(out, h5, cv, jobs, "fixture", True)
            self.assertEqual(study.read(out / "status.json")["verified_folds"], 10)
            study.execute(out, h5, cv, jobs, "fixture", True)
            for plan in plans:
                folder = study.verify_training(out, plan, cv, True)
                cfg = study.read(folder / "config.json")
                self.assertTrue(folder.is_relative_to(out))
                self.assertEqual(cfg["git_commit"], "fixture")
                self.assertEqual(cfg["settings_sha256"], digest(plan))
                self.assertEqual(study.read(folder.parent / "settings.json"), plan)
                self.assertEqual(cfg["inference_bn"], "per_knee")
                self.assertEqual(cfg["validation_bn"], "per_knee")
                study.evaluate(out, plan, cv, "oai", h5, cv["test_ids"], "cpu", True)
                for i in range(1, 6):
                    with np.load(folder.parent / "oai" / f"test_pred_fold{i}.npz") as z:
                        self.assertEqual(z["ids"].tolist(), cv["test_ids"])
                        self.assertEqual("prob_jsnl" in z, plan["task"] == "kl_oarsi")
                (folder / "config.json").write_text("{}")
                with self.assertRaises(ValueError):
                    study.verify_training(out, plan, cv, True)
