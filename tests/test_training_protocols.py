"""Tie the training settings and the publication registry to the model code."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from kneeoa.methods.ours import ablation_loss_weight as loss_study
from kneeoa.methods.ours.losses import CrossEntropy_MultiTask
from kneeoa.methods.ours.model import HEADS, build_model
from kneeoa.methods.ours.p0_study import plans
from kneeoa.numerics.archives import MODELS


class TrainingProtocols(unittest.TestCase):
    def test_refit_settings(self):
        joint = plans()[1]
        args = SimpleNamespace(epochs=200, smoke_dir=None, device="cuda", h5="input.h5")
        common = None
        for weight in (0.2, 0.5, 1.0):
            directory = Path(f"weight_{weight}")
            with patch.object(loss_study, "train_five_folds") as run:
                loss_study.train(weight, directory, args)
            cfg = vars(run.call_args.args[0]).copy()
            self.assertEqual(cfg.pop("oarsi_weight"), weight)
            self.assertEqual(cfg.pop("CHECKPOINT_DIR"), str(directory))
            if common is not None:
                self.assertEqual(cfg, common)
            common = cfg
        for key, field in (
            ("task", "task"),
            ("SEED", "seed"),
            ("BATCH_SIZE", "batch_size"),
            ("NUM_EPOCHS", "epochs"),
            ("missing", "missing"),
            ("bn_momentum", "bn_momentum"),
            ("inference_bn", "inference_bn"),
        ):
            self.assertEqual(common[key], joint[field])
        self.assertEqual(common["LEARNING_RATE"], joint["optimizer"]["lr"])
        self.assertEqual(common["WEIGHT_DECAY"], joint["optimizer"]["weight_decay"])
        self.assertEqual(common["scheduler_loss"], joint["scheduler"]["monitor"])
        self.assertEqual(list(common["OARSI_TASKS"]), joint["heads"])

    def test_feature_weight_on_observed_heads_only(self):
        outputs = {h: torch.arange(2 * n, dtype=torch.float32).view(2, n) for h, n in HEADS.items()}
        labels = {h: torch.tensor([0, -999]) for h in HEADS}
        labels["ostl"][0] = -999
        per_head = {h: F.cross_entropy(x[:1], labels[h][:1]) for h, x in outputs.items() if h != "ostl"}
        for w in (0.2, 0.5, 1.0):
            criterion = CrossEntropy_MultiTask() if w == 0.5 else CrossEntropy_MultiTask(oarsi_weight=w)
            value, losses = criterion(outputs, labels)
            self.assertEqual(set(losses), set(per_head))
            expected = sum((1 if h == "kl" else w) * v for h, v in per_head.items()) / len(per_head)
            torch.testing.assert_close(value, expected)

    def test_table_ii_networks_and_ensembles(self):
        from kneeoa.methods.densenet_drs.model_stats import BUILDERS
        from kneeoa.methods.hcgn.model_stats import build_model as hcgn
        from kneeoa.methods.tiulpin2018.model import KneeNet
        from kneeoa.methods.tiulpin2020.model import Grader

        def count(net):
            return sum(p.numel() for p in net.parameters())

        singles = {
            "ours/kl": count(build_model("kl")),
            "ours/kl_oarsi": count(build_model("kl_oarsi")),
            "hcgn/kl": count(hcgn(pretrained=False)),
            "densenet_drs/antonycnn/kl": count(BUILDERS["antonycnn"]()),
            "dense_single": count(BUILDERS["densenet121"]()),
            "t18_single": count(KneeNet()),
            "tiulpin2020/kl": count(Grader("kl")),
            "joint_a": count(Grader("joint_a")),
            "joint_b": count(Grader("joint_b")),
        }
        members = {name: (n,) for name, n in singles.items()}
        for ensemble, single in [
            ("kl_ensemble", "ours/kl"),
            ("kl_oarsi_ensemble", "ours/kl_oarsi"),
            ("tiulpin2018/kl", "t18_single"),
            ("densenet_drs/densenet121_drs/kl", "dense_single"),
        ]:
            members[ensemble] = members[single] * 3
        members["tiulpin2020/kl_oarsi"] = (singles["joint_a"], singles["joint_b"])
        self.assertEqual({m.key: m.parameters for m in MODELS}, members)
        for model in MODELS:
            self.assertEqual(model.specification()["Parameters"], sum(members[model.key]))
            self.assertEqual(
                model.specification()["Input_KiB"],
                torch.empty(model.shape, dtype=torch.float32).nbytes / 1024,
            )
