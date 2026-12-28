from torch import nn
import torch.nn.functional as F


class CrossEntropy_MultiTask(nn.Module):
    def __init__(self, class_weights=None, oarsi_weight=0.5):
        super(CrossEntropy_MultiTask, self).__init__()
        self.oarsi_weight = oarsi_weight
        self.class_weights = {}
        if class_weights is not None:
            # normalize each task's weight tensor
            for task, w in class_weights.items():
                if w is not None:
                    self.class_weights[task] = w / w.mean()
                else:
                    self.class_weights[task] = None

    def forward(self, outputs, targets):
        total_loss = 0
        loss_dict = {}
        num_tasks = 0

        for task, preds in outputs.items():
            valid = targets[task] != -999
            if not valid.any():
                continue
            weights = self.class_weights.get(task, None)
            l = F.cross_entropy(
                preds[valid],
                targets[task][valid].long(),
                weight=weights,
                reduction="mean"
            )
            task_weight = 1.0 if task == 'kl' else self.oarsi_weight
            total_loss += l * task_weight
            loss_dict[task] = l.item()
            num_tasks += 1

        if num_tasks > 0:
            total_loss = total_loss / num_tasks
        return total_loss, loss_dict
