"""CPU integration on artificial inputs, including model selection and output integrity."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pydicom
import torch
from test_grid41 import synthetic
from test_p0_training import fixture

from kneeoa import preflight, reproduction as job
from kneeoa.data.cv_protocol import digest, validate_protocol
from kneeoa.evaluation import most_export
from kneeoa.evaluation.most_oarsi import match_paper, save_member
from kneeoa.explainability import cam, perturb
from kneeoa.methods.ours import mil_inference as mil
from kneeoa.methods.ours import p0_ensemble as ensemble
from kneeoa.methods.ours import p0_study as study
from kneeoa.methods.ours.dataset import KneeMILDataset
from kneeoa.numerics.kl import scores
from kneeoa.preflight import require_sources
from kneeoa.publication.drawing import register
from kneeoa.publication.matrices import Matrices
from kneeoa.publication.tables import render


class Reproduction(unittest.TestCase):
    def test_launcher_paths_relative_to_private_config(self):
        example = Path(job.__file__).resolve().parents[2] / "docs/reproduction.example.json"
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp).resolve() / "study files"
            private.mkdir()
            config = private / "experiment.json"
            config.write_bytes(example.read_bytes())
            run = private / "run-01"
            base = private / "baselines"
            cfg = job.settings(config, run)
            expected = {
                "hcgn": "hcgn/kl",
                "antony": "densenet_drs/antonycnn/kl",
                "dense": "densenet_drs/densenet121/kl",
                "drs": "densenet_drs/densenet121_drs/kl",
                "scheme": "t18/runs/scheme_c",
                "tiulpin": "t20/runs/tiulpin2020",
                "most_cache": "t20/inputs/most",
            }
            for key, leaf in expected.items():
                self.assertEqual(cfg[key], base / leaf)
            files = job.configs(cfg, run)
            models = files["inputs.json"]["models"]
            scheme = cfg["scheme"]
            self.assertEqual(files["images.json"]["scheme"], scheme)
            self.assertEqual(models["t18_single"], scheme / "results/single/tiulpin2018/kl")
            self.assertEqual(models["tiulpin2018/kl"], scheme / "results/ensemble/tiulpin2018/kl")
            for key in ("joint_a", "joint_b", "tiulpin2020/kl", "tiulpin2020/kl_oarsi"):
                self.assertEqual(models[key], cfg["tiulpin"] / Path(key).name)
            self.assertEqual(files["inputs.json"]["most_cache"], cfg["most_cache"])
            self.assertFalse(base.exists())

    def test_staged_grid_check_before_baselines(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), patch("os.umask"):
            root = Path(tmp).resolve()
            run = root / "job"
            config = root / "experiment.json"
            paths = {key: key for key in job.REQUIRED | set(job.H5)}
            config.write_text(json.dumps(paths))

            def invoke(stage):
                with patch.object(sys, "argv", ["study", stage, "--config", str(config), "--out", str(run)]):
                    job.main()

            with patch.object(job, "launch") as launch, patch.object(preflight, "oai_sources") as sources:
                invoke("prepare")
                invoke("grid-check")
                cfg = job.settings(config, run)
                sources.assert_called_once_with(cfg, full=True)
                args = ("--out", run / "grid", "--images", cfg["images"], "--points", cfg["points"])
                launch.assert_called_with("methods.ours.grid_study", "check", *args)
                self.assertFalse((run / "inputs.checked.json").exists())
                with patch.object(preflight, "require_sources"), patch.object(
                    preflight, "inputs", return_value={"protocol": "fixed"}
                ) as inputs, patch("kneeoa.methods.ours.resume.require_training_gpu"):
                    for step, full in [("check", True), ("p0", False), ("grid", True)]:
                        invoke(step)
                        inputs.assert_called_with(cfg, job.baseline_dirs(cfg), full=full)
                    launch.assert_called_with("methods.ours.grid_study", "all", *args,
                                              "--mil-inference-device", mil.resolve("auto"))
                config.write_text(json.dumps(paths | {"scheme": "another-scheme"}))
                with self.assertRaisesRegex(ValueError, "Changed configuration at job.json"):
                    invoke("grid-check")

    def test_all_stops_before_training_if_grid_check_fails(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), patch("os.umask"):
            root = Path(tmp).resolve()
            config = root / "experiment.json"
            config.write_text(json.dumps({key: key for key in job.REQUIRED | set(job.H5)}))
            args = ["study", "all", "--config", str(config), "--out", str(root / "job")]
            with (
                patch.object(sys, "argv", args),
                patch.object(preflight, "require_sources") as required,
                patch.object(preflight, "oai_sources", side_effect=ValueError("missing image")),
                patch("kneeoa.methods.ours.resume.require_training_gpu"),
                patch.object(job, "launch") as launch,
            ):
                with self.assertRaisesRegex(ValueError, "missing image"):
                    job.main()
                required.assert_called_once()
                launch.assert_called_once_with("data.generate_cv_folds", "--restore")

    def test_full_study_rechecks_headers_before_grid_cache_reuse(self):
        from kneeoa.methods.ours import grid_study

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), patch("os.umask"):
            root = Path(tmp).resolve()
            cv, h5, images = synthetic(root)
            config = root / "experiment.json"
            paths = {key: key for key in job.REQUIRED | set(job.H5)}
            paths.update(oai=h5.name, points=images.name, images=images.name)
            config.write_text(json.dumps(paths))
            run = root / "job"

            def invoke(step):
                args = ["study", step, "--config", str(config), "--out", str(run)]
                with patch.object(sys, "argv", args):
                    job.main()

            def grid_check():
                out = run / "grid"
                out.mkdir(exist_ok=True)
                grid_study.run(out, h5, images, images, "synthetic", smoke_dir=root, check=True)

            with (
                patch.object(preflight, "load_protocol", return_value=cv),
                patch.object(preflight, "require_sources"),
                patch("kneeoa.methods.ours.resume.require_training_gpu"),
                patch.object(job, "launch") as launch,
            ):
                invoke("prepare")  # The fixture already has a split.
                launch.side_effect = lambda *args: grid_check()
                invoke("grid-check")
                cache = run / "grid/cache/grid.h5"
                before = study.sha(cache)
                path = images / (cv["test_ids"][0][:-2] + ".dcm")
                ds = pydicom.dcmread(path)
                del ds.PatientID
                ds.save_as(path)
                launch.reset_mock()
                for step in ("grid-check", "check", "grid"):
                    with self.assertRaisesRegex(ValueError, "test PatientID mismatch"):
                        invoke(step)
                launch.assert_not_called()
                self.assertEqual(study.sha(cache), before)
                # Standalone patch extraction needs no attribution identifiers.
                (root / "standalone").mkdir()
                grid_study.run(root / "standalone", h5, images, images, "synthetic",
                               smoke_dir=root, check=True)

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
            for plan in study.plans():
                for ds, (path, ids) in cohorts.items():
                    study.evaluate(p0, plan, cv, ds, path, ids, "cpu", True)
            with patch.object(study, "selected_model", wraps=study.selected_model) as selected:
                ensemble.evaluate(extra, p0, cv, cohorts, fixture=True, device="cpu")
            self.assertEqual(selected.call_count, 40)
            self.assertEqual({call.args[1]["seed"] for call in selected.call_args_list}, {21, 84})
            archive = extra / "results"
            self.assertEqual(len(list(archive.rglob("test_pred_fold*.npz"))), 80)
            self.assertEqual(len(study.read(archive / "inputs.json")["seed42"]), 4)
            with patch.object(study, "selected_model") as selected:
                ensemble.evaluate(extra, p0, cv, cohorts, fixture=True, device="cpu")
                selected.assert_not_called()
            for plan in study.plans():
                for ds, (path, ids) in cohorts.items():
                    task = plan["task"]
                    primary = study.directory(p0, plan).parent / ds
                    for f in range(1, 6):
                        with np.load(archive / f"seed42/ours/{task}/{ds}/test_pred_fold{f}.npz") as data:
                            mil.check_member(primary, data, task, f, ids)
                            changed = dict(data)
                        changed["logits_kl"] += 1  # Same grades, different raw logits.
                        with self.assertRaisesRegex(ValueError, "Ensemble member differs"):
                            mil.check_member(primary, changed, task, f, ids)
                    if task == "kl" or ds == "oai":
                        before = (primary / "completed.json").read_bytes()
                        with patch.object(study, "selected_model", wraps=study.selected_model) as reload:
                            study.evaluate(p0, plan, cv, ds, path, ids, "cpu", True, verify_full=True)
                            self.assertEqual(reload.call_count, 5)
                        self.assertEqual((primary / "completed.json").read_bytes(), before)
            # Keep the actual checkpoint and logit checks. Only the study split and
            # training length differ in this small fixture.
            primary_joint = study.directory(p0, study.plans()[1]).parent
            settings = dict(refit=p0, ours_ensemble=archive, models={"ours/kl_oarsi": primary_joint})
            verify_train = study.verify_training
            with (patch("kneeoa.refits.verified"), patch.object(most_export, "load_protocol", return_value=cv),
                  patch.object(most_export, "PORTABLE_SHA256", digest(cv)),
                  patch.object(study, "verify_training",
                               side_effect=lambda root, plan, cv: verify_train(root, plan, cv, True))):
                dirs = most_export.sources(settings, "ours", study.sha(most))
                self.assertEqual(dirs["s42"], primary_joint / "most")
                self.assertEqual(set(dirs), {"s21", "s42", "s84"})
            # Standalone evaluation recreates a missing primary folder once, never a partial one.
            primary = study.directory(p0, study.plans()[0]).parent / "oai"
            primary.rename(root / "saved")
            archive.rename(root / "saved-ensemble")
            with patch.object(mil, "capture", wraps=mil.capture) as capture:
                ensemble.evaluate(extra, p0, cv, cohorts, fixture=True, device="cpu")
                self.assertEqual(capture.call_count, 45)
            with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
                torch.cuda, "get_device_name", return_value="test device"
            ), self.assertRaisesRegex(ValueError, "Existing predictions differ"):
                ensemble.evaluate(extra, p0, cv, cohorts, fixture=True, device="auto")
            logit = primary / "mil_logits/fold1.npz"
            raw = logit.read_bytes()
            for data in (None, raw + b"modified"):
                if data is None:
                    logit.unlink()
                else:
                    logit.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "missing seed-42 logits"):
                    ensemble.evaluate(extra, p0, cv, cohorts, fixture=True, device="cpu")
            logit.write_bytes(raw)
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
                    directory = (study.directory(p0, plan).parent / "most" if seed == 42 else
                                 archive / f"seed{seed}/ours/kl_oarsi/most")
                    with np.load(directory / f"joint_logits/fold{fold}.npz") as saved:
                        self.assertEqual(set(saved.files), {"ids", *outputs})
                        np.testing.assert_array_equal(saved["ids"], ext)
                        for head in outputs:
                            np.testing.assert_array_equal(saved[head], outputs[head].numpy())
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
                ensemble.evaluate(extra, p0, cv, cohorts, fixture=True, device="cpu")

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
