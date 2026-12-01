"""TAP: frozen CLIP, class statistics, template calibration, posterior fusion.

Only the method used for the paper's 18 evaluations is implemented. No replay,
adapters, backbone optimization, hyperparameter search, or baseline methods.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TAP(nn.Module):
    def __init__(self, clip_model, config):
        super().__init__()
        self.clip_model = clip_model.eval()
        self.clip_model.requires_grad_(False)
        self.config = config
        self.alpha = float(config["gda_qda_shrinkage"])
        self.gamma = float(config["clip_poe_gamma"])
        self.reg = float(config["covariance_reg"])
        self.visual_temperature = float(config["clip_poe_gda_temperature"])
        self.text_temperature = float(config["clip_poe_text_temperature"])
        self.logit_scale = float(config["clip_poe_logit_scale"])
        if not (0 <= self.alpha <= 1 and 0 <= self.gamma <= 1):
            raise ValueError("alpha and gamma must be in [0, 1].")
        if min(self.reg, self.visual_temperature, self.text_temperature, self.logit_scale) <= 0:
            raise ValueError("Regularization, temperatures, and logit scale must be positive.")
        if config.get("template_weight_strength", 1.0) != 1.0:
            raise ValueError("TAP uses direct softmax template weights (strength=1).")
        for name in ("class_ids", "class_counts"):
            self.register_buffer(name, torch.empty(0, dtype=torch.long))
        self.register_buffer("total_count", torch.zeros((), dtype=torch.long))
        for name in ("class_means", "scatter_total", "class_text_features", "class_template_weights"):
            self.register_buffer(name, torch.empty(0, 0))
        for name in ("class_scatter", "class_covariance", "class_precision"):
            self.register_buffer(name, torch.empty(0, 0, 0))
        self.register_buffer("class_logdet", torch.empty(0))
        self.register_buffer("bias", torch.empty(0))

    @property
    def device(self):
        return self.class_ids.device

    @property
    def num_classes(self):
        return self.class_ids.numel()

    def train(self, mode=True):
        super().train(mode)
        self.clip_model.eval()
        return self

    def encode_image(self, images):
        with torch.inference_mode():
            features = self.clip_model.encode_image(images)
        # Normalize outside inference_mode so template gradients can use features.
        return F.normalize(features.detach().float(), p=2, dim=-1, eps=1e-12)

    @torch.no_grad()
    def update_statistics(self, features, labels):
        # Match the original implementation: normalize on CPU before transfer
        # when features were collected from the current task's image loader.
        features = F.normalize(features.detach().float(), p=2, dim=-1, eps=1e-12)
        labels = labels.detach().reshape(-1).to(features.device, torch.long)
        if features.ndim != 2 or len(features) != len(labels) or not len(labels):
            raise ValueError("Expected nonempty [N,D] features and [N] labels.")
        features, labels = features.to(self.device), labels.to(self.device)
        new_ids = torch.unique(labels, sorted=True)
        expected = torch.arange(self.num_classes, self.num_classes + len(new_ids), device=self.device)
        if not torch.equal(new_ids, expected):
            raise ValueError("New classes must be disjoint, contiguous incremental IDs.")
        dim = features.shape[1]
        if not self.num_classes:
            self.class_means = features.new_empty((0, dim))
            self.scatter_total = features.new_zeros((dim, dim))
            self.class_scatter = features.new_empty((0, dim, dim))
        elif self.class_means.shape[1] != dim:
            raise ValueError("Feature dimension changed between tasks.")
        means, counts, scatters = [], [], []
        task_scatter = torch.zeros_like(self.scatter_total)
        for class_id in new_ids:
            rows = features[labels == class_id]
            mean = rows.mean(dim=0)  # Do not L2-normalize class means.
            centered = rows - mean
            scatter = centered.T @ centered
            means.append(mean)
            counts.append(len(rows))
            scatters.append(scatter)
            task_scatter.add_(scatter)
        self.class_ids = torch.cat((self.class_ids, new_ids))
        self.class_counts = torch.cat((self.class_counts, torch.tensor(counts, device=self.device)))
        self.class_means = torch.cat((self.class_means, torch.stack(means)))
        self.class_scatter = torch.cat((self.class_scatter, torch.stack(scatters)))
        self.scatter_total = self.scatter_total + task_scatter
        self.total_count = self.total_count + len(features)
        self.rebuild_covariances()

    @torch.no_grad()
    def rebuild_covariances(self):
        # Old empirical statistics stay fixed; their regularized covariances
        # change when the shared covariance is updated at each new task.
        shared = self.scatter_total / float(max(int(self.total_count) - self.num_classes, 1))
        denominator = (self.class_counts.float() - 1).clamp_min(1).view(-1, 1, 1)
        individual = self.class_scatter / denominator
        covariance = self.alpha * individual + (1 - self.alpha) * shared.unsqueeze(0)
        identity = torch.eye(self.class_means.shape[1], dtype=torch.float32, device=self.device)
        covariance = covariance + self.reg * identity.unsqueeze(0)
        cholesky = torch.linalg.cholesky(covariance)
        self.class_covariance = covariance
        self.class_precision = torch.cholesky_inverse(cholesky)
        self.class_logdet = 2 * cholesky.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
        self.bias = torch.full((self.num_classes,), -math.log(self.num_classes), device=self.device)

    @torch.no_grad()
    def build_template_features(self, names, templates, tokenizer):
        vectors = []
        for name in names:
            tokens = tokenizer([template.format(name) for template in templates]).to(self.device)
            vectors.append(F.normalize(self.clip_model.encode_text(tokens).float(), p=2, dim=1))
        return torch.stack(vectors)

    def fit_template_weights(self, loader, template_features):
        count, num_templates, _ = template_features.shape
        cfg = self.config
        uniform = torch.full((count, num_templates), 1 / num_templates, device=self.device)
        if num_templates == 1 or cfg["template_weight_epochs"] == 0:
            return uniform
        logits = nn.Parameter(torch.zeros((count, num_templates), device=self.device))
        optimizer = torch.optim.Adam((logits,), lr=cfg["template_weight_lr"])
        old_centers = self.class_text_features.detach()
        template_features = template_features.detach()
        self.eval()
        for _ in range(cfg["template_weight_epochs"]):
            for _, images, labels in loader:
                with torch.no_grad():
                    image_features = self.encode_image(images.to(self.device))
                # Retain the original direct-weight computation graph (rho=1).
                weights = 0.0 * torch.full_like(logits, 1 / num_templates) + 1.0 * F.softmax(logits, dim=1)
                current = F.normalize((weights.unsqueeze(-1) * template_features).sum(dim=1),
                                      p=2, dim=1, eps=1e-12)
                centers = current if old_centers.numel() == 0 else torch.cat((old_centers, current))
                scores = self.logit_scale * (image_features @ centers.T)
                targets = torch.searchsorted(self.class_ids, labels.to(self.device, torch.long))
                ce = F.cross_entropy(scores / self.text_temperature, targets)
                uniform_log = float(np.log(1 / num_templates))
                learned = F.softmax(logits, dim=1)
                kl = (learned * (learned.clamp_min(1e-12).log() - uniform_log)).sum(dim=1).mean()
                loss = ce + cfg["template_weight_entropy"] * kl
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite template optimization loss.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return F.softmax(logits, dim=1).detach()

    @torch.no_grad()
    def append_text_centers(self, template_features, weights):
        if weights.shape != template_features.shape[:2]:
            raise ValueError("One weight is required per class and template.")
        if not torch.allclose(weights.sum(1), torch.ones_like(weights[:, 0]), atol=1e-5):
            raise ValueError("Template weights must sum to one.")
        centers = F.normalize((weights.unsqueeze(-1) * template_features).sum(dim=1),
                              p=2, dim=1, eps=1e-12)
        # Preserve the second normalization in the original text-center append.
        centers = F.normalize(centers, p=2, dim=1, eps=1e-12)
        if self.class_text_features.numel() == 0:
            self.class_text_features, self.class_template_weights = centers, weights.detach()
        else:
            self.class_text_features = torch.cat((self.class_text_features, centers))
            self.class_template_weights = torch.cat((self.class_template_weights, weights.detach()))
        if len(self.class_text_features) != self.num_classes:
            raise ValueError("Visual classes and calibrated text centers disagree.")

    def fit_task(self, loader, names, templates, tokenizer):
        """Use current-task images only; keep statistics and text centers afterward."""
        self.eval()
        features, labels = [], []
        for _, images, targets in loader:
            features.append(self.encode_image(images.to(self.device)).cpu())
            labels.append(targets.detach().to(device="cpu", dtype=torch.long))
        if not features:
            raise ValueError("The task has no training images.")
        self.update_statistics(torch.cat(features), torch.cat(labels))
        del features, labels
        template_features = self.build_template_features(names, templates, tokenizer)
        weights = self.fit_template_weights(loader, template_features)
        self.append_text_centers(template_features, weights)

    def forward(self, images):
        if not self.num_classes or len(self.class_text_features) != self.num_classes:
            raise RuntimeError("Fit both experts before inference.")
        features = self.encode_image(images)
        differences = features.unsqueeze(1) - self.class_means.unsqueeze(0)
        quadratic = torch.einsum("bcd,cde,bce->bc", differences, self.class_precision, differences)
        visual = -0.5 * (quadratic + self.class_logdet.unsqueeze(0)) + self.bias.unsqueeze(0)
        semantic = self.logit_scale * (features @ self.class_text_features.T)
        log_visual = F.log_softmax(visual / self.visual_temperature, dim=1)
        log_semantic = F.log_softmax(semantic / self.text_temperature, dim=1)
        # Argmax of these scores equals argmax of the normalized fused posterior.
        return (1 - self.gamma) * log_visual + self.gamma * log_semantic


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for _, images, labels in loader:
        scores = model(images.to(model.device))
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite prediction scores.")
        columns = scores.topk(min(5, model.num_classes), dim=1, largest=True, sorted=True).indices
        predicted = model.class_ids[columns[:, 0]].cpu()
        correct += int((predicted == labels).sum())
        total += len(labels)
    if total == 0:
        raise ValueError("Empty test set.")
    # Original experiments round each stage to two decimals before averaging.
    return {"top1": float(np.around(correct * 100 / total, decimals=2)),
            "correct": correct, "total": total}
