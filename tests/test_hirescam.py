import unittest

import torch

from kneeoa.explainability.cam import ensemble, explain, positive
from kneeoa.explainability import cam
from kneeoa.methods.ours.model import build_model, set_eval_bn
from kneeoa.methods.tiulpin2018.gradcam import gradcam as paired_gradcam
from kneeoa.methods.tiulpin2018.model import KneeNet


class TestAttribution(unittest.TestCase):
    def test_bag_gradient(self):
        torch.manual_seed(15)
        x = torch.randn(2, 41, 1, 16, 16)
        for task in ("kl", "kl_oarsi"):
            net = set_eval_bn(build_model(task).eval(), "per_knee")
            result = explain(net, x, [1, 3], return_details=True)
            a = []
            hook = cam.target_layer(net).register_forward_hook(lambda m, i, out: a.append(out))
            output = net(list(x))[0]
            hook.remove()
            z = output if task == "kl" else output["kl"]
            g, = torch.autograd.grad(z[0, 1] + z[1, 3], a)
            raw = cam.resize_bag((a[0] * g).sum(1).relu())
            torch.testing.assert_close(result["maps"], cam.knee_scale(raw))
            # Averaging the spatial gradients would silently restore Grad-CAM.
            spatial_mean = g.mean((-2, -1), keepdim=True)
            legacy = cam.knee_scale(cam.resize_bag((a[0] * spatial_mean).sum(1).relu()))
            self.assertFalse(torch.allclose(legacy, result["maps"]))
            self.assertFalse(cam.target_layer(net)._forward_hooks)

    def test_positive_after_channel_sum(self):
        x = torch.tensor([[[[1., -1.]], [[-2., 1.]]]])
        torch.testing.assert_close(positive(x, x), torch.tensor([[[5., 2.]]]))
        torch.testing.assert_close(positive(x, torch.ones_like(x)), torch.zeros(1, 1, 2))

    def test_scheme_c_equals_autograd(self):
        torch.manual_seed(42)
        x = torch.randn(2, 2, 128, 128)
        nets = [KneeNet().eval() for _ in range(3)]
        scores, y, heat = ensemble(nets, x)
        refs = [paired_gradcam(net, x, y) for net in nets]
        torch.testing.assert_close(scores, sum(r[0] for r in refs))
        torch.testing.assert_close(y, scores.argmax(1))
        torch.testing.assert_close(heat, torch.stack([r[2] for r in refs]).mean(0))

    def test_perturbation_engines_match_clean_graph(self):
        self.compare_engines('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA hardware required')
    def test_cuda_perturbation_engines_match_clean_graph(self):
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            self.compare_engines('cuda')

    def compare_engines(self, device):
        from copy import deepcopy
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from kneeoa.explainability import perturb
        from kneeoa.explainability.workflow import TASKS

        torch.manual_seed(31)
        for task in TASKS:
            paired = task == 'tiulpin'
            raw = torch.rand((2, 2, 128, 128) if paired else (2, 41, 16, 16))
            normalized = (raw - .5) / .25
            if paired:
                nets = [KneeNet().eval() for _ in range(3)]
                z, targets, heat = ensemble(nets, normalized)
                expected = cam.branch_grid(heat)
                loaded = [deepcopy(net).to(device) for net in nets]
                with patch.object(perturb, 'load_ensemble', return_value=(loaded, (.5, .25))):
                    engine = perturb.Scheme(dict(scheme=None), {}, task, 1, device)
            else:
                net = set_eval_bn(build_model(task).eval(), 'per_knee')
                ref = explain(net, normalized.unsqueeze(2), return_details=True)
                z, targets, expected = ref['logits'], ref['targets'], ref['maps']
                scaler = SimpleNamespace(mean=torch.tensor(.5), std=torch.tensor(.25))
                with patch.object(perturb, 'load_ours', return_value=(net, scaler)):
                    engine = perturb.Bag(dict(ours=Path('.')), {}, task, 1, device)
            scores, maps = engine.run(raw, [targets.to(device)])
            torch.testing.assert_close(scores, engine.run(raw)[0], atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(scores, z, atol=.002, rtol=1e-5)
            perturb.check_maps(perturb.grid(maps[:, 0].numpy(), paired), expected.numpy(), paired)
