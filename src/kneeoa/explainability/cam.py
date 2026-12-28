"""Predicted-KL explanations. Keep all patches in one differentiable bag."""
import torch
from torch.nn import functional as F


def target_layer(model):
    # Differentiate the actual per-knee BN output, before ReLU.
    return model.patch_feature_extractor.conv_block3[1]


def knee_scale(maps):
    """Scale each nonnegative [B,41,16,16] tensor per knee, never per patch."""
    if maps.ndim != 4 or maps.shape[1:] != (41, 16, 16) or not maps.is_floating_point():
        raise ValueError('Expected floating [B,41,16,16] maps')
    if not torch.isfinite(maps).all() or (maps < 0).any():
        raise ValueError('Expected finite nonnegative maps')
    if maps.dtype in (torch.float16, torch.bfloat16):
        maps = maps.float()
    peak = maps.amax((1, 2, 3), keepdim=True)
    return maps / peak.clamp_min(1e-20)


def _check(model, inputs):
    if any(m.training for m in model.modules()):
        raise ValueError('Set the entire model to evaluation mode')
    if inputs.ndim != 5 or not len(inputs) or inputs.shape[1:] != (41, 1, 16, 16):
        raise ValueError('Expected nonempty [B,41,1,16,16] inputs')
    if not inputs.is_floating_point() or not torch.isfinite(inputs).all():
        raise ValueError('Expected finite floating inputs')


def _kl(outputs):
    return outputs['kl'] if isinstance(outputs, dict) else outputs


def predict_logits(model, inputs):
    """Return [B,5] KL logits for either Ours model."""
    _check(model, inputs)
    return _kl(model(list(inputs))[0])


def resize_bag(cam):
    return F.interpolate(cam[:, None], size=16, mode='bilinear',
                         align_corners=False).reshape(-1, 41, 16, 16)


@torch.enable_grad()
def bag_gradients(model, inputs, targets):
    activations = []
    layer = target_layer(model)
    hook = layer.register_forward_hook(lambda m, args, out: activations.append(out))
    try:
        output, _, _, _ = model(list(inputs.detach().requires_grad_(True)))
    finally:
        hook.remove()
    logits = _kl(output)
    target = logits.argmax(1) if targets is None else torch.as_tensor(targets, device=logits.device)
    if (target.dtype != torch.long or target.shape != (len(inputs),)
            or ((target < 0) | (target >= 5)).any()):
        raise ValueError('Expected one integer KL class in 0-4 per knee')
    score = logits.gather(1, target[:, None])
    a, = activations
    grad, = torch.autograd.grad(score.sum(), a)
    return logits.detach(), target, a.detach(), grad


def positive(activation, gradient):
    """Return unscaled, positive maps before interpolation."""
    return (activation * gradient).sum(1).relu()


@torch.no_grad()
def explain(model, inputs, targets=None, *, return_details=False):
    """Post-BN, pre-ReLU. The gradient includes the dependence of attention on the bag."""
    _check(model, inputs)
    if torch.is_inference_mode_enabled():
        raise ValueError("Attribution requires autograd outside inference_mode")
    logits, target, a, grad = bag_gradients(model, inputs, targets)
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid MIL logits")
    raw = resize_bag(positive(a, grad))
    maps = knee_scale(raw)
    if return_details:
        return dict(logits=logits, targets=target, raw=raw, maps=maps)
    return maps


def branch_cam(net, features, targets):
    """Exact derivative of the eval-mode linear head after branch-wise GAP."""
    if net.training or features.shape[1:] != (2, 256, 10, 10):
        raise ValueError("Expected two terminal 10x10 feature planes in eval mode")
    weights = net.classifier.weight[targets].view(-1, 2, 256, 1, 1) / 100
    return (features * weights).sum(2).relu()


@torch.no_grad()
def ensemble(nets, pair, targets=None):
    """Select the class by summed logits, rectify each member, then average."""
    if len(nets) != 3 or any(net.training for net in nets):
        raise ValueError("Expected three evaluation networks")
    parts = [net(pair, return_maps=True) for net in nets]
    scores = sum(z for z, _ in parts)
    y = scores.argmax(1) if targets is None else torch.as_tensor(targets, device=pair.device)
    if y.shape != (len(pair),) or y.dtype != torch.long or ((y < 0) | (y >= 5)).any():
        raise ValueError("Expected one KL class per knee")
    maps = [branch_cam(net, torch.stack(a, dim=1), y)
            for net, (_, a) in zip(nets, parts, strict=True)]
    return scores, y, torch.stack(maps).mean(0)


def branch_grid(raw):
    maps = F.interpolate(raw, size=128, mode="bilinear", align_corners=False)
    return maps / maps.amax((1, 2, 3), keepdim=True).clamp_min(1e-20)
