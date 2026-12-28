"""Offline invariants for Tiulpin 2020. No patient data or downloads."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

from kneeoa.evaluation.cohorts import HEADS
from kneeoa.methods.tiulpin2020.dataset import augmentation, statistics, tensor
from kneeoa.methods.tiulpin2020.experiment import arrays, train
from kneeoa.methods.tiulpin2020.model import (
    CONFIGS,
    ORDER,
    Grader,
    loss,
    predictions,
    start_epoch,
)
from kneeoa.methods.tiulpin2020.preprocessing import ensure_cache, validate
from kneeoa.methods.tiulpin2020.roi import extract, read_xray
from kneeoa.methods.tiulpin2020.study import OUTPUTS, output_scores


class Inputs(unittest.TestCase):
    def setUp(self):
        self.image = (
            np.random.default_rng(42).integers(4096, size=(700, 800)).astype(float)
        )
        self.pts = np.zeros((74, 2))
        self.pts[[47, 63]] = [[230, 300], [570, 400]]
        self.pts[[12, 24]] = [[245, 290], [575, 330]]
        self.roi, self.row = extract(self.image, self.pts, [0.4, 0.2], "L")

    def test_plateau(self):
        mat = np.vstack([self.row["roi_to_source"], [0, 0, 1]])
        xy = np.linalg.inv(mat) @ np.array([[230, 570], [300, 400], [1, 1]])
        np.testing.assert_allclose(xy[1, 0], xy[1, 1])
        np.testing.assert_allclose(mat @ [154.5, 154.5, 1], [405, 330, 1])
        np.testing.assert_allclose(
            np.linalg.norm(np.diag([0.2, 0.4]) @ mat[:2, :2], axis=0), 140 / 310
        )

    def test_flip_right(self):
        right, row = extract(self.image, self.pts, [0.4, 0.2], "R")
        np.testing.assert_array_equal(right, self.roi[:, ::-1])
        np.testing.assert_allclose(
            np.array(row["roi_to_source"]) @ [309, 0, 1],
            np.array(self.row["roi_to_source"]) @ [0, 0, 1],
        )

    def test_anchors_in_combined_file(self):
        from kneeoa.methods.tiulpin2020.roi import bilateral

        combined = np.zeros((148, 2))
        combined[[47, 63, 121, 137]] = np.vstack([self.pts[[47, 63]]] * 2)
        combined[[12, 24, 86, 98]] = np.vstack([self.pts[[12, 24]]] * 2)
        combined[136] = [455, 340]
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "bilateral"
            np.savetxt(
                base.with_suffix(".pts"), combined, header="{", footer="}", comments=""
            )
            for side, pts in bilateral(base).items():
                _, row = extract(self.image, pts, [0.4, 0.2], side)
                self.assertEqual(row["plateau_indices"], [47, 63])
                np.testing.assert_allclose(
                    np.array(row["roi_to_source"]) @ [154.5, 154.5, 1], [405, 330]
                )

    def test_femur_tilt_has_no_effect_at_fixed_center(self):
        other = self.pts.copy()
        other[[12, 24], 1] = other[[24, 12], 1]
        roi, row = extract(self.image, other, [0.4, 0.2], "L")
        self.assertEqual(row, self.row)
        np.testing.assert_array_equal(roi, self.roi)

    def test_old_cache_rejected(self):
        from kneeoa.data.cv_protocol import digest

        rows = {"01_L": dict(kl=2, flipped=False)}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "roi").mkdir()
            (d / "roi" / "01_L.png").touch()
            (d / "manifest.json").write_text(json.dumps(rows))
            (d / "summary.json").write_text(
                json.dumps(
                    dict(dataset="oai", sample=False, manifest_sha256=digest(rows))
                )
            )
            with self.assertRaisesRegex(ValueError, "Incompatible plateau"):
                validate(d, "oai", {"01_L": 2})

            rows["01_L"]["plateau_indices"] = [47, 63]
            (d / "manifest.json").write_text(json.dumps(rows))
            (d / "summary.json").write_text(
                json.dumps(
                    dict(dataset="oai", sample=False, manifest_sha256=digest(rows))
                )
            )
            with self.assertRaisesRegex(ValueError, "Incompatible femoral"):
                validate(d, "oai", labels={"01_L": 2})

    def test_border(self):
        _, row = extract(self.image, self.pts * 0.4, [0.4, 0.2], "L")
        self.assertGreater(row["padding_pixels"], 0)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            extract(self.image, self.pts * 0, [0.4, 0.2], "L")

    def test_dicom(self):
        with patch("pydicom.dcmread") as read:
            d = read.return_value
            d.PhotometricInterpretation = "MONOCHROME1"
            d.pixel_array = self.image
            d.get = {"PixelSpacing": [0.4, 0.2], "ImagerPixelSpacing": "bad"}.get
            im, row = read_xray("mock")
            np.testing.assert_array_equal(im, self.image.max() - self.image)
            self.assertEqual(row["spacing_mm"], [0.4, 0.2])

    def test_center(self):
        x = tensor(self.roi)
        self.assertEqual(tuple(x.shape), (3, 300, 300))
        np.testing.assert_array_equal((255 * x[0]).numpy(), self.roi[5:-5, 5:-5])
        self.assertTrue(torch.equal(x[0], x[2]))

    def test_bad_size(self):
        with self.assertRaises(ValueError):
            tensor(self.roi[1:])

    def test_augmented_replay(self):
        tf = augmentation()

        def run():
            random.seed(42)
            return tensor(self.roi, tf)

        x = run()
        self.assertTrue(torch.equal(run(), x))
        self.assertFalse(torch.equal(x, tensor(self.roi)))

    def test_cache_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "01.dcm").touch()
            for side in "LR":
                np.savetxt(
                    root / f"01_{side}.pts",
                    self.pts,
                    header="{",
                    footer="}",
                    comments="",
                )
            d = root / "cache"
            labels = {"01_L": 2}
            with patch(
                "kneeoa.methods.tiulpin2020.preprocessing.read_xray",
                return_value=(self.image, dict(spacing_mm=[0.4, 0.2])),
            ):
                ensure_cache(d, "oai", root, root, labels, None)
            state = random.getstate()
            a = statistics(d, list(labels), {"01_L": [2]})
            self.assertEqual(random.getstate(), state)
            self.assertEqual(a, statistics(d, list(labels), {"01_L": [2]}))
            cv2.imwrite(str(d / "roi" / "01_L.png"), 255 - self.roi)
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                validate(d, "oai", labels)


class Training(unittest.TestCase):
    def test_actual_architecture(self):
        for c, n in zip(CONFIGS, [26049269, 26098445, 25570317], strict=True):
            model = Grader(c).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()), n)
            with torch.no_grad():
                out = model(torch.randn(1, 3, 300, 300))
            self.assertEqual(tuple(out), ORDER[:1] if c == "kl" else ORDER)
            for h, z in out.items():
                self.assertEqual(tuple(z.shape), (1, 5 if h == "kl" else 4))

    def test_seeded_head_initialization(self):
        import pretrainedmodels

        for config, backbone in CONFIGS.items():
            torch.manual_seed(42)
            getattr(pretrainedmodels, backbone)(pretrained=None)
            nn.Linear(2048, 1)
            expected = [
                nn.Linear(2048, 5 if i == 0 else 4)
                for i in range(1 if config == "kl" else 7)
            ]
            torch.manual_seed(42)
            model = Grader(config)
            for head, ref in zip(model.heads.values(), expected, strict=True):
                self.assertTrue(torch.equal(head[1].weight, ref.weight))
                self.assertTrue(torch.equal(head[1].bias, ref.bias))

    def test_mask_order_and_gradients(self):
        self.assertEqual([ORDER.index(h) for h in HEADS], [0, 6, 3, 5, 4, 1, 2])
        targets = torch.tensor([[4, 0, 1, 2, -999, 3, 1], [1, 1, 2, -999, -999, 0, 2]])
        z = {
            h: torch.randn(2, 5 if h == "kl" else 4, requires_grad=True) for h in ORDER
        }
        result = loss(z, targets)
        expected = 0
        for j, h in enumerate(HEADS):
            items = [
                -z[h][i].log_softmax(0)[v]
                for i, v in enumerate(targets[:, j])
                if v != -999
            ]
            if items:
                expected += sum(items) / len(items)
        torch.testing.assert_close(result, expected / 7)
        result.backward()
        self.assertEqual(z["ostm"].grad.count_nonzero(), 0)
        self.assertEqual(z["osfm"].grad[1].count_nonzero(), 0)
        self.assertGreater(z["osfm"].grad[0].count_nonzero(), 0)

    def test_schedule_bn_and_moments(self):
        m = nn.Module()
        m.encoder = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        m.heads = nn.Linear(2, 1)
        initial = m.encoder[0].weight.detach().clone()
        opt = start_epoch(m, 1)
        self.assertEqual(opt.param_groups[0]["lr"], 0.01)
        m.heads(m.encoder(torch.randn(4, 2))).sum().backward()
        opt.step()
        self.assertTrue(torch.equal(initial, m.encoder[0].weight))
        self.assertEqual(m.encoder[1].num_batches_tracked, 1)
        for i in range(2, 21):
            opt = start_epoch(m, i, opt)
            self.assertEqual(
                [g["lr"] for g in opt.param_groups], [0.001 if i == 2 else 0.0001] * 2
            )
            self.assertTrue(m.encoder[0].weight.requires_grad)
            self.assertEqual(opt.state[m.heads.weight]["step"], 1)

    def test_leakage(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            train(None, "kl", None, None, None, ["01_R"], ["01_L"], None, "cpu", 0)

    def test_ensemble(self):
        a = torch.tensor([[1.0, 0.0, 4.0, 3.0, 2.0]])
        b = torch.tensor([[9.0, 3.0, 1.0, 2.0, 0.0]])
        p = predictions({"kl": a}, {"kl": b})["kl"]
        torch.testing.assert_close(p, ((a + b) / 2).softmax(1))
        self.assertFalse(torch.allclose(p, (a.softmax(1) + b.softmax(1)) / 2))
        self.assertEqual(OUTPUTS["kl_oarsi"], ["joint_a", "joint_b"])
        self.assertEqual(OUTPUTS["joint_a"], ["joint_a"])
        self.assertEqual(OUTPUTS["kl"], ["kl"])
        with self.assertRaises(ValueError):
            predictions({"kl": a}, {"kl": b[:, :4]})

    def test_exchange(self):
        labels = {"001_L": [1, 2, 3, -999, 0, 2, 1], "002_R": [2, 1, 0, 3, 1, 2, 0]}
        z = {h: torch.randn(2, 5 if h == "kl" else 4) for h in ORDER}
        out = arrays(list(labels), labels, "most", z)
        self.assertEqual(set(out), {"ids", "true_kl", "prob_kl", "pred_kl"})
        self.assertEqual(out["ids"][0], "001_L")
        out = arrays(list(labels), labels, "oai", z)
        self.assertEqual(out["true_osfm"][0], -999)
        self.assertEqual(output_scores(out)["osfm"]["n"], 1)


class Selection(unittest.TestCase):
    def setUp(self):
        from kneeoa.methods.tiulpin2020.verify import check_history

        self.check = check_history
        self.record = dict(
            epoch=2,
            history=[
                dict(
                    epoch=i,
                    updates=178,
                    val_loss=1 if i in (2, 4) else 2,
                    lr=[0.01] if i == 1 else [0.001 if i == 2 else 0.0001] * 2,
                )
                for i in range(1, 21)
            ],
        )

    def test_first_minimum(self):
        self.check(self.record, 178)

    def test_wrong_selection(self):
        self.record["epoch"] = 4
        with self.assertRaises(ValueError):
            self.check(self.record, 178)

    def test_wrong_lr(self):
        self.record["history"][1]["lr"][0] = 1e-5
        with self.assertRaises(ValueError):
            self.check(self.record, 178)

    def test_wrong_sampler_length(self):
        with self.assertRaises(ValueError):
            self.check(self.record, 177)
