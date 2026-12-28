"""CPU integration on artificial inputs, including model selection and output integrity."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from test_p0_training import fixture

from kneeoa import reproduction as job
from kneeoa.data.cv_protocol import validate_protocol
from kneeoa.evaluation.most_oarsi import match_paper, save_member
from kneeoa.explainability import cam, perturb
from kneeoa.methods.ours import p0_ensemble as ensemble
from kneeoa.methods.ours import p0_study as study
from kneeoa.methods.ours.dataset import KneeMILDataset
from kneeoa.numerics.kl import scores
from kneeoa.preflight import require_sources
from kneeoa.publication.drawing import register
from kneeoa.publication.matrices import Matrices
from kneeoa.publication.tables import render


class Reproduction(unittest.TestCase):
    def test_patient_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = fixture(root)
            reference = json.loads((root / "splits.json").read_text())
            validate_protocol(protocol, reference, smoke=True)
            fold = protocol["folds"][0]
            fold["train"].append(fold["val"].pop())
            with self.assertRaisesRegex(ValueError, "leakage"):
                validate_protocol(protocol, reference, smoke=True)

    def test_job_paths_and_changed_input(self):
        path = Path(job.__file__).resolve().parents[2] / "docs/reproduction.example.json"
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            jobfile = r / "example.json"
            jobfile.write_bytes(path.read_bytes())
            run = r / "job"
            cfg = job.settings(jobfile, run)
            with self.assertRaises(FileNotFoundError):
                require_sources(cfg, True)
            with self.assertRaises(ValueError):
                job.settings(jobfile, cfg["images"] / "logs")
            values = job.configs(cfg, run)["inputs.json"]
            self.assertEqual(values["most_seeds"], values["most_oarsi"]["ours"])
            self.assertEqual(len(values["models"]), 12)
            dst = r / "proof.json"
            job.bind(dst, values)
            job.bind(dst, values)
            with self.assertRaisesRegex(ValueError, "Changed"):
                job.bind(dst, values | dict(refit=r / "foreign"))
            self.assertEqual(json.loads(dst.read_text())["refit"], str(run / "p0"))

    def test_five_fold_cpu_pipeline(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cv = fixture(root)
            h5 = root / "fixture.h5"
            # Separate synthetic external IDs. Neither cohort contains study data.
            most = root / "external.h5"
            keys = cv["test_ids"]
            ext = ["external" + key for key in keys]
            with h5py.File(h5) as src, h5py.File(most, "x") as dst:
                for a, b in zip(keys, ext, strict=True):
                    src.copy(a, dst, name=b)
            p0, extra = root / "p0", root / "other"
            for out, plans in [(p0, study.plans()), (extra, ensemble.plans())]:
                out.mkdir()
                study.execute(out, h5, cv, study.prepare(h5, cv, plans, True), "synthetic", True)
            cohorts = {"oai": (h5, keys), "most": (most, ext)}
            ensemble.evaluate(extra, p0, cv, cohorts, fixture=True)
            archive = extra / "results"
            self.assertEqual(len(list(archive.rglob("test_pred_fold*.npz"))), 80)
            ensemble.evaluate(extra, p0, cv, cohorts, fixture=True)
            plans = {
                p["seed"]: p for p in [*study.plans(), *ensemble.plans()] if p["task"] == "kl_oarsi"
            }
            pooled = np.zeros((4, 4), dtype=int)
            for fold in range(1, 6):
                for seed, plan in plans.items():
                    train = study.directory(p0 if seed == 42 else extra, plan)
                    model, tr = study.selected_model(train, plan, cv, fold, "cpu")
                    ds = KneeMILDataset(most, ext, "kl", tr)
                    bags = torch.stack([ds[i][0] for i in range(len(ds))])
                    with torch.inference_mode():
                        outputs = model(list(bags))[0]
                    save_member(root, f"s{seed}", fold, ext, outputs)
                    with np.load(
                        archive / f"seed{seed}/ours/kl_oarsi/most/test_pred_fold{fold}.npz"
                    ) as z:
                        np.testing.assert_array_equal(z["ids"], ext)
                        np.testing.assert_array_equal(outputs["kl"].numpy(), z["logits_kl"])
                    if seed == 42 and fold == 1:
                        self.check_explanation(model, tr, ds, bags, outputs)
                with np.load(archive / f"ensemble/ours/kl_oarsi/oai/test_pred_fold{fold}.npz") as z:
                    np.add.at(pooled, (z["true_jsnm"], z["pred_jsnm"]), 1)
            self.check_assets(pooled, root)
            # The same class prediction is insufficient if even one CPU logit differs.
            changed = root / "changed"
            changed.mkdir()
            with np.load(root / "s21_1.npz") as z:
                data = dict(z)
            data["kl"] += 1
            np.savez(changed / "s21_1.npz", **data)
            with self.assertRaisesRegex(ValueError, "Changed paper"):
                match_paper(root, changed, 1)
            (archive / "inputs.json").write_text("{}")
            with self.assertRaises(ValueError):
                ensemble.evaluate(extra, p0, cv, cohorts, fixture=True)

    def check_explanation(self, model, tr, ds, bags, outputs):
        ref = cam.explain(model, bags[:1], return_details=True)
        torch.testing.assert_close(ref["logits"], outputs["kl"][:1])
        with patch.object(perturb, "load_ours", return_value=(model, tr)):
            engine = perturb.Bag({"ours": Path(".")}, None, "kl_oarsi", 1, "cpu")
        x = ds.load(ds.sample_group_names[0])[0].reshape(1, 41, 16, 16)
        y = ref["targets"].numpy()
        pos = perturb.masks(False, 0, 1, 1)
        block = perturb.forward_block(engine, x, y, pos, 0, 1)
        np.testing.assert_allclose(block[0], ref["logits"].numpy(), atol=0.002, rtol=1e-5)
        metric = perturb.score_block(False, y, pos, *block)
        self.assertEqual(metric.shape, (1, 4))
        self.assertTrue(np.isfinite(metric).all())

    def check_assets(self, matrix, root):
        values = scores(matrix)
        layout = root / "layout"
        layout.mkdir()
        (layout / "Table_III.tex").write_text(r"QWK = \StudyCell{accuracy}{qwk}")
        render({"qwk": values["qwk"]}, root / "tables", layout)
        self.assertIn(f"{values['qwk']:.2f}", (root / "tables/Table_III.tex").read_text())
        register()
        plot = Matrices(root)
        plot.oarsi = [
            dict(
                panel="JSNM",
                true=i,
                predicted=j,
                pooled_count=matrix[i, j],
                fraction=matrix[i, j] / matrix[i].sum(),
            )
            for i, j in np.ndindex(matrix.shape)
        ]
        plot.matrices(5, "oai", ["JSNM"], 1)
        self.assertTrue((root / "Figure_5.pdf").read_bytes().startswith(b"%PDF"))
