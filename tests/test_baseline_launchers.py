"""Exercise the public Bash launchers in a disposable checkout, without CUDA."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = {
    "hcgn": "hcgn.sh",
    "dense": "densenet_drs.sh",
    "t18": "tiulpin2018/run.sh",
    "t20": "tiulpin2020/run.sh",
}

# The shell, lock, Git and path checks are real. Replace only the Python jobs.
RECORDER = """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
if args == ["-V"]:
    sys.exit(0)
if "-c" in args:
    action = "device"
elif "-m" in args:
    action = args[args.index("-m") + 1].split(".")[-1]
else:
    action = args[-1]
with open(os.environ["TRACE"], "a") as f:
    f.write(json.dumps([action, args, {key: os.getenv(key) for key in (
        "CUDA_VISIBLE_DEVICES", "KNEEOA_RUNS", "KNEEOA_SPLIT_DIR", "KNEEOA_REVISION",
        "MOST_IMAGES", "MOST_POINTS", "MOST_ROOT", "KNEEOA_MOST_H5", "WEIGHTS")}]) + "\\n")
if action == os.getenv("FAIL_AT"):
    sys.exit(17)
"""


class BaselineLaunchers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name).resolve()
        self.repo = work / "clean checkout"
        self.base = work / "private inputs" / "baselines"
        self.trace = work / "actions.jsonl"
        self.scripts = self.repo / "scripts/methods"
        for name in ["baseline.sh", *LAUNCHERS.values()]:
            path = self.scripts / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "scripts/methods" / name, path)
        py = work / "method python"
        py.write_text(RECORDER)
        py.chmod(0o700)
        self.env = dict(
            PATH=os.environ["PATH"], HOME=str(work), PY=str(py), TRACE=str(self.trace),
            CUDA_VISIBLE_DEVICES="GPU-assigned", DEVICE="cuda",
            KNEEOA_RUNS=str(self.base), KNEEOA_SPLIT_DIR=str(work / "splits"),
            KNEEOA_OAI_H5=str(work / "oai.h5"), KNEEOA_MOST_H5=str(work / "most.h5"),
            OAI_IMAGES=str(work / "OAI images"), OAI_POINTS=str(work / "OAI points"),
            MOST_IMAGES=str(work / "MOST images"), MOST_POINTS=str(work / "MOST points"),
        )
        for args in (("init", "-q"), ("add", "."), ("-c", "user.name=test", "-c",
                     "user.email=test@example.org", "commit", "-qm", "fixture")):
            subprocess.run(["git", *args], cwd=self.repo, env=self.env, check=True)

    def launch(self, key, *args, status=0, **env):
        self.trace.write_text("")
        job = self.base / key
        result = subprocess.run(
            ["bash", str(self.scripts / LAUNCHERS[key]), *args], cwd=self.repo,
            env=dict(self.env, JOB=str(job), ROI_DIR=str(self.base / "roi" / key), **env),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        self.trace_rows = [json.loads(line) for line in self.trace.read_text().splitlines()]
        for _, _, values in self.trace_rows:
            for name in ("MOST_IMAGES", "MOST_POINTS", "KNEEOA_MOST_H5"):
                self.assertEqual(values[name], self.env.get(name))
            if "MOST_ROOT" in self.env:
                self.assertEqual(values["MOST_ROOT"], self.env["MOST_ROOT"])
            if status == 0:
                self.assertEqual(values["CUDA_VISIBLE_DEVICES"], self.env.get("CUDA_VISIBLE_DEVICES"))
            if key in ("t18", "t20"):
                self.assertEqual(values["KNEEOA_SPLIT_DIR"], str(job / "splits_qc_v2"))
                self.assertEqual(values["KNEEOA_REVISION"], (job / "REVISION").read_text().strip())
            if key == "t20":
                self.assertEqual(values["WEIGHTS"], str(job / "weights"))
            else:
                self.assertEqual(values["KNEEOA_RUNS"], str(job / "runs" if key == "t18" else self.base))
        return [row[0] for row in self.trace_rows]

    def test_hcgn_and_dense_jobs(self):
        for key in ("hcgn", "dense"):
            self.assertEqual(self.launch(key, "prepare"), ["generate_cv_folds", "preprocessing", "preprocessing"])
            for dataset, (_, args, _) in zip(("oai", "most"), self.trace_rows[1:], strict=True):
                self.assertEqual(args[args.index("prepare") + 1], dataset)
                self.assertEqual(args[args.index("--out") + 1], str(self.base / "roi" / key / dataset))
            jobs = [()] if key == "hcgn" else [("antonycnn", "42"), *[("densenet121", s) for s in ("42", "21", "84")]]
            for job in jobs:
                train = "train_k_fold" if key == "hcgn" else "train"
                self.assertEqual(self.launch(key, "train", *job), ["device", train])
                if job:
                    args = self.trace_rows[-1][1]
                    self.assertEqual([args[args.index(k) + 1] for k in ("--model", "--seed")], list(job))
                self.assertEqual(self.launch(key, "test", *job), ["inference_k_fold"] * 2)
                self.assertEqual([a[a.index("--dataset") + 1] for _, a, _ in self.trace_rows], ["oai", "most"])
        self.assertEqual(self.launch("dense", "test-ensemble", "densenet121"), ["inference_k_fold"] * 2)
        for _, args, _ in self.trace_rows:
            start = args.index("--seeds") + 1
            self.assertEqual(args[start:start + 3], ["42", "21", "84"])
            self.assertIn("--skip-complete", args)

    def test_tiulpin_failed_stage_retry_and_verification(self):
        self.assertEqual(self.launch("t18", "all", FAIL_AT="oai", status=17), ["device", "preflight", "oai"])
        self.assertEqual(self.launch("t18", "all"),
                         ["device", "preflight", "oai", "most", "gpu", "ready", "scheme_c", "scores"])
        (self.base / "t18/runs/scheme_c/results").mkdir(parents=True)
        self.assertEqual(self.launch("t18", "all"), ["scores"])
        self.assertEqual(self.launch("t20", "all", FAIL_AT="study", status=17), ["device", "study"])
        self.assertEqual(self.launch("t20", "all"), ["device", "study", "verify"])
        (self.base / "t20/study_summary.json").touch()
        self.assertEqual(self.launch("t20", "all", status=1), [])
        self.assertEqual(self.launch("t20", "verify"), ["verify"])
        for key in ("t18", "t20"):
            revision = self.base / key / "REVISION"
            revision.write_text("old")
            self.assertEqual(self.launch(key, "all", status=1), [])
            self.assertEqual(revision.read_text(), "old")

    def test_legacy_most_root_and_single_gpu_host(self):
        for name in ("MOST_IMAGES", "MOST_POINTS", "CUDA_VISIBLE_DEVICES"):
            del self.env[name]
        self.env["MOST_ROOT"] = str(self.base / "legacy layout")
        for key in LAUNCHERS:
            with self.subTest(method=key):
                self.assertTrue(self.launch(key, "all" if key in ("t18", "t20") else "prepare"))

    def test_allocation_and_checkout_guards(self):
        commands = {"t18": ("all",), "t20": ("all",), "hcgn": ("train",),
                    "dense": ("train", "densenet121", "42")}
        for key, args in commands.items():
            for device in ("", "0,1"):
                self.assertEqual(self.launch(key, *args, CUDA_VISIBLE_DEVICES=device, status=2), [])
            self.assertEqual(self.launch(key, *args, FAIL_AT="device", status=17), ["device"])
        with (self.scripts / "baseline.sh").open("a") as f:
            f.write("# edited\n")
        for key, args in commands.items():
            self.assertEqual(self.launch(key, *args, status=1), [])
