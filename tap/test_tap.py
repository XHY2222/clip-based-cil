"""Small CPU checks; no images, downloads, or pretrained weights required."""
import copy
import json
from pathlib import Path
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from tap import TAP, evaluate


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8, bias=False)

    def encode_image(self, images):
        return self.linear(images)

    def encode_text(self, tokens):
        return self.linear(tokens.float())


def tokenizer(strings):
    return torch.tensor([[sum(s.encode()) % (i + 11) for i in range(8)] for s in strings])


def loader(start):
    images = torch.randn(16, 8)
    labels = torch.arange(start, start + 2).repeat_interleave(8)
    return DataLoader(TensorDataset(torch.arange(16), images, labels), batch_size=7)


class TAPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.cfg = json.loads((Path(__file__).parent / "configs/b0/imagenetr.json").read_text())

    def test_incremental_freezing_and_pooled_covariance(self):
        model = TAP(TinyEncoder(), self.cfg)
        templates = ["a photo of {}", "a drawing of {}"]
        original_encoder = copy.deepcopy(model.clip_model.state_dict())
        model.fit_task(loader(0), ["cat", "dog"], templates, tokenizer)
        old = {k: getattr(model, k).clone() for k in
               ("class_means", "class_scatter", "class_text_features", "class_template_weights")}
        second = loader(2)
        model.fit_task(second, ["bird", "fish"], templates, tokenizer)
        for k, value in old.items():
            torch.testing.assert_close(getattr(model, k)[:2], value, rtol=0, atol=0)
        pooled = model.class_scatter.sum(0) / (int(model.total_count) - model.num_classes)
        individual = model.class_scatter / (model.class_counts.float() - 1)[:, None, None]
        expected = model.alpha * individual + (1 - model.alpha) * pooled + model.reg * torch.eye(8)
        torch.testing.assert_close(model.class_covariance, expected)
        for k, value in original_encoder.items():
            torch.testing.assert_close(model.clip_model.state_dict()[k], value, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.clip_model.parameters()))
        self.assertEqual(evaluate(model, second)["total"], 16)
        self.assertFalse(any(k in model.__dict__ for k in ("train_loader", "images", "features")))

    def test_single_template_and_duplicate_task(self):
        model = TAP(TinyEncoder(), self.cfg)
        batch = loader(0)
        model.fit_task(batch, ["cat", "dog"], ["a photo of {}"], tokenizer)
        torch.testing.assert_close(model.class_template_weights, torch.ones(2, 1))
        with self.assertRaises(ValueError):
            model.fit_task(batch, ["cat", "dog"], ["a photo of {}"], tokenizer)

    def test_fusion_matches_weighted_product(self):
        model = TAP(TinyEncoder(), self.cfg)
        model.fit_task(loader(0), ["cat", "dog"], ["a photo of {}"], tokenizer)
        images = torch.randn(5, 8)
        model.gamma = 0
        visual = model(images)
        model.gamma = 1
        semantic = model(images)
        model.gamma = 0.35
        expected = 0.65 * visual + 0.35 * semantic
        torch.testing.assert_close(F.softmax(model(images), dim=1), F.softmax(expected, dim=1))


if __name__ == "__main__":
    unittest.main()
