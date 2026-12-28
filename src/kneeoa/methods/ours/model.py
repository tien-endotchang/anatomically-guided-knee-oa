"""Joint-KneeOA-Grading model.py (73b06a1), OAI MIL models."""
import torch
import torch.nn as nn
import torch.nn.functional as F


BN_MOMENTUM = 0.01


class BagBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm over the patches of each knee, for several knees in one call.

    The original code ran one knee at a time, so training statistics never mix
    knees. This gives the same output, gradients and running averages. A plain
    BatchNorm2d on the whole batch would be a different model.
    """
    n_bags = 1
    eval_bn = "running"

    def __init__(self, num_features):
        super().__init__(num_features, momentum=BN_MOMENTUM)

    def forward(self, x):
        if not self.training and self.eval_bn == 'per_knee':
            # Each (knee, channel) has its own population moments over P,H,W.
            # No persistent buffers. Keep the statistics in the autograd graph.
            b, c = self.n_bags, self.num_features
            groups = x.unflatten(0, (b, -1)).transpose(0, 1).flatten(1, 2)
            y = F.batch_norm(groups, None, None, self.weight.repeat(b),
                             self.bias.repeat(b), True, 0., self.eps)
            return y.unflatten(1, (b, c)).transpose(0, 1).flatten(0, 1)
        if not self.training or self.n_bags == 1:
            return super().forward(x)
        bags, channels = self.n_bags, self.num_features
        # Treat every (knee, channel) pair as its own channel.
        x = x.unflatten(0, (bags, -1)).transpose(0, 1).flatten(1, 2)
        mean, var = x.new_zeros(bags * channels), x.new_zeros(bags * channels)
        # Capture per-knee statistics in temporary buffers. self.momentum below
        # controls the persistent running statistics used at evaluation.
        x = F.batch_norm(x, mean, var, self.weight.repeat(bags), self.bias.repeat(bags),
                         training=True, momentum=1.0, eps=self.eps)
        with torch.no_grad():  # Same result as one running update per knee, in order.
            keep = 1 - self.momentum
            decay = self.momentum * keep ** torch.arange(bags - 1, -1, -1, device=x.device, dtype=x.dtype)
            for running, value in ((self.running_mean, mean), (self.running_var, var)):
                running.mul_(keep ** bags).add_(decay @ value.view(bags, channels))
            self.num_batches_tracked += bags
        return x.unflatten(1, (bags, channels)).transpose(0, 1).flatten(0, 1)


class PatchFeatureExtractor(nn.Module):
    def __init__(self, output_embedding_dim=128, num_channels=32, dropout_rate=0.4):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, num_channels, kernel_size=3, padding=1),
            BagBatchNorm2d(num_channels), # ADDED
            nn.ReLU(),
            nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1),
            BagBatchNorm2d(num_channels), # ADDED
            nn.ReLU(),
            nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1),
            BagBatchNorm2d(num_channels), # ADDED
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 16x16 -> 8x8
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(num_channels, num_channels*2, kernel_size=3, padding=1),
            BagBatchNorm2d(num_channels*2), # ADDED
            nn.ReLU(),
            nn.Conv2d(num_channels*2, num_channels*2, kernel_size=3, padding=1),
            BagBatchNorm2d(num_channels*2), # ADDED
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 8x8 -> 4x4
        )
        self.conv_block3 = nn.Sequential( # ADDED
            nn.Conv2d(num_channels*2, num_channels*4, kernel_size=3, padding=1),
            BagBatchNorm2d(num_channels * 4),
            nn.ReLU(),
            nn.MaxPool2d(2, 2) # 4x4 -> 2x2
        )

        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=dropout_rate)
        fc_input_size = (num_channels * 4) * 2 * 2 # Recalculate based on 2x2 output
        self.fc = nn.Linear(fc_input_size, output_embedding_dim)

    def forward(self, x_patch, n_bags=1): # (n_bags * N_patches, C, H, W), knees in order
        for module in self.modules():
            if isinstance(module, BagBatchNorm2d):
                module.n_bags = n_bags
        x = self.conv_block1(x_patch)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.flatten(x)
        embedding = self.fc(x)
        embedding = self.dropout(embedding)
        return embedding


class MILAggregator(nn.Module):
    def __init__(self, input_embedding_dim, aggregation_type='attention', dropout_rate=0.4):
        super().__init__()
        self.input_embedding_dim = input_embedding_dim
        self.aggregation_type = aggregation_type

        if self.aggregation_type == 'attention':
            self.attention_V = nn.Linear(input_embedding_dim, 128)
            self.attention_U = nn.Linear(input_embedding_dim, 128)
            self.attention_w = nn.Linear(128, 1) # Outputs one score per patch embedding
        elif self.aggregation_type not in ['mean', 'max']:
            raise ValueError("Unsupported aggregation type")

        self.dropout = nn.Dropout(p=dropout_rate) # ADDED

    def forward(self, patch_embeddings_bag): # ([batch,] N_patches, embedding_dim)
        if patch_embeddings_bag.nelement() == 0: # Handle empty bag
            raise ValueError("Empty MIL input")

        att_scores = None
        if self.aggregation_type == 'mean':
            aggregated_features = torch.mean(patch_embeddings_bag, dim=-2) # ([batch,] embedding_dim)
        elif self.aggregation_type == 'max':
            aggregated_features, _ = torch.max(patch_embeddings_bag, dim=-2) # ([batch,] embedding_dim)
        elif self.aggregation_type == 'attention':
            A_V = torch.tanh(self.attention_V(patch_embeddings_bag)) # ([batch,] N_patches, 128)
            A_U = torch.sigmoid(self.attention_U(patch_embeddings_bag)) # ([batch,] N_patches, 128) # Gating
            att_scores_unnorm = self.attention_w(A_V * A_U) # ([batch,] N_patches, 1) element-wise product
            att_scores_unnorm = self.dropout(att_scores_unnorm) # Option 2: Dropout scores before softmax
            att_scores = F.softmax(att_scores_unnorm, dim=-2) # over the patches of each knee

            aggregated_features = torch.sum(att_scores * patch_embeddings_bag, dim=-2) # ([batch,] embedding_dim)
        else: # Should not happen due to init check
            raise ValueError("Unsupported aggregation type")

        if aggregated_features.ndim == 1:
            aggregated_features = aggregated_features.unsqueeze(0) # (1, embedding_dim)

        aggregated_features = self.dropout(aggregated_features) # APPLY DROPOUT
        return att_scores, aggregated_features # ADDED


# Multi-head design adapted from Tiulpin and Saarakkala (2020). See THIRD_PARTY_NOTICES.md.
class MultiTaskHead(nn.Module):
    def __init__(self, n_feats, class_counts):
        super().__init__()
        for i, count in enumerate(class_counts):
            self.add_module(f'head_{i}', nn.Linear(n_feats, count))

    def forward(self, features):
        return [head(features) for head in self.children()]


def encode_bags(model, list_of_patch_bags):
    """All knees in one pass. Every knee has the same number of patches."""
    if not len(list_of_patch_bags) or any(not bag.numel() for bag in list_of_patch_bags):
        raise ValueError("Empty MIL input")
    bags = torch.stack(list(list_of_patch_bags)) # (batch, N_patches, C, H, W)
    embeddings = model.patch_feature_extractor(bags.flatten(0, 1), n_bags=len(bags))
    embeddings = embeddings.unflatten(0, bags.shape[:2]) # (batch, N_patches, embedding_dim)
    att_scores, aggregated_features = model.aggregator(embeddings)
    if att_scores is not None: # None for mean or max aggregation
        att_scores = att_scores.flatten(0, 1) # (batch * N_patches, 1)
    return embeddings, att_scores, aggregated_features


class CompleteMILModel(nn.Module):
    def __init__(self, feature_extractor_out_dim, num_classes, aggregation_type='attention'):
        super().__init__()
        self.patch_feature_extractor = PatchFeatureExtractor(output_embedding_dim=feature_extractor_out_dim)
        self.aggregator = MILAggregator(input_embedding_dim=feature_extractor_out_dim,
                                        aggregation_type=aggregation_type)
        self.classifier = nn.Linear(feature_extractor_out_dim, num_classes)

    def forward(self, list_of_patch_bags): # list of tensors, each (N_patches, C, H, W)
        embeddings, att_scores, aggregated_features = encode_bags(self, list_of_patch_bags)
        # (batch, num_classes), (batch * N_patches, 1), list of (N_patches, embedding_dim), (batch, embedding_dim)
        return self.classifier(aggregated_features), att_scores, list(embeddings), aggregated_features


class CompleteMILModel_MultiTask_imedslab(nn.Module):
    def __init__(self, feature_extractor_out_dim, oai_task_num_classes, aggregation_type='attention'):
        super().__init__()
        self.oai_task_num_classes = oai_task_num_classes
        self.patch_feature_extractor = PatchFeatureExtractor(output_embedding_dim=feature_extractor_out_dim)
        self.aggregator = MILAggregator(input_embedding_dim=feature_extractor_out_dim,
                                        aggregation_type=aggregation_type)

        self.oai_heads = MultiTaskHead(feature_extractor_out_dim, oai_task_num_classes.values())

    def forward(self, list_of_patch_bags):
        embeddings, att_scores, aggregated_features = encode_bags(self, list_of_patch_bags)
        predictions = dict(zip(self.oai_task_num_classes, self.oai_heads(aggregated_features)))
        return predictions, att_scores, embeddings, aggregated_features


HEADS = dict(kl=5, jsnm=4, jsnl=4, osfm=4, ostm=4, ostl=4, osfl=4)


def build_model(task):
    """Keep the original checkpoint head order, including the two tibial heads."""
    if task == 'kl':
        return CompleteMILModel(128, 5)
    if task == 'kl_oarsi':
        heads = HEADS.copy()
        return CompleteMILModel_MultiTask_imedslab(128, heads)
    raise ValueError(task)


def checkpoint_selection(task):
    return {'kl': 'kl', 'kl_oarsi': 'avg'}[task]


def validation_qwk(task, metrics):
    """KL alone or the unweighted mean of all seven validation QWKs."""
    names = ['kl'] if task == 'kl' else list(HEADS)
    if set(metrics) != set(names):
        raise ValueError(f'Expected validation metrics for {names}')
    return sum(metrics[name]['kappa'] for name in names) / len(names)


def set_eval_bn(model, mode):
    if mode not in ('running', 'per_knee'):
        raise ValueError(f'Unknown inference normalization: {mode}')
    for layer in model.modules():
        if isinstance(layer, BagBatchNorm2d):
            layer.eval_bn = mode
    return model
