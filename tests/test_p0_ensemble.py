"""Verify the seeds and within-fold logit aggregation, including missing labels."""

import unittest

import numpy as np
import torch

from kneeoa.methods.ours import p0_ensemble as ensemble
from kneeoa.methods.ours import p0_study as study


class Ensemble(unittest.TestCase):
    def test_plans(self):
        plans = ensemble.plans()
        self.assertEqual(
            [(p["task"], p["seed"]) for p in plans],
            [("kl", 21), ("kl", 84), ("kl_oarsi", 21), ("kl_oarsi", 84)],
        )
        for original in study.plans():
            for p in plans:
                if p["task"] == original["task"]:
                    self.assertEqual({k for k in p if p[k] != original[k]}, {"seed", "run", "output"})

    def test_logit_sum(self):
        rng = np.random.default_rng(7)
        data = {
            s: dict(
                ids=np.arange(4),
                true_jsnl=np.array([0, 1, -999, 3]),
                logits_jsnl=rng.normal(size=(4, 4)),
            )
            for s in ensemble.SEEDS
        }
        rows, scores = ensemble.combine(data, ["jsnl"])
        expected = sum(m["logits_jsnl"] for m in data.values())
        np.testing.assert_array_equal(rows["logits_jsnl"], expected)
        np.testing.assert_array_equal(rows["prob_jsnl"], torch.tensor(expected).softmax(1).numpy())
        self.assertEqual(scores["jsnl"]["n"], 3)
        with self.assertRaises(ValueError):
            ensemble.combine({42: data[42]}, ["jsnl"])
        data[21]["ids"] = np.arange(4)[::-1]
        with self.assertRaises(ValueError):
            ensemble.combine(data, ["jsnl"])
