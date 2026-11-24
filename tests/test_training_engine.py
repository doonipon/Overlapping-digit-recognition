"""Kiểm thử vòng lặp P04 bằng mô hình giả, không cần CapsNet hoàn chỉnh."""

import unittest

import torch
from torch import nn

from overlap_digits.training.engine import train_one_epoch, validate_one_epoch


def fake_capsule_lengths(capsules: torch.Tensor) -> torch.Tensor:
    """Mô phỏng hàm capsule_lengths của P03 trong các bài kiểm thử."""
    return torch.linalg.vector_norm(capsules, dim=-1)


class FakeCapsNet(nn.Module):
    """Mô hình nhỏ tạo đủ 65 capsule, chỉ phục vụ kiểm thử giao diện."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1, 65 * 16)

    def forward(self, images):
        values = images.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        return self.projection(values).reshape(-1, 65, 16)


def fake_margin_loss(scores, class_ids):
    """Loss giả khả vi; kiểm tra cách truyền scores và nhãn vào loss_fn."""
    targets = torch.nn.functional.one_hot(class_ids, num_classes=65).to(scores.dtype)
    return ((scores - targets) ** 2).mean()


class TrainingEngineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = FakeCapsNet()
        self.images = torch.rand(4, 1, 36, 36)
        self.class_ids = torch.tensor([3, 37, 42, 64], dtype=torch.long)
        self.loader = [(self.images, self.class_ids)]

    def test_train_one_epoch_updates_parameters_and_returns_metrics(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        before = self.model.projection.weight.detach().clone()
        result = train_one_epoch(
            self.model, self.loader, optimizer, fake_margin_loss, "cpu", fake_capsule_lengths
        )
        self.assertEqual(result["sample_count"], 4)
        self.assertGreaterEqual(result["loss"], 0.0)
        self.assertGreaterEqual(result["all_label_accuracy"], 0.0)
        self.assertLessEqual(result["all_label_accuracy"], 1.0)
        self.assertFalse(torch.equal(before, self.model.projection.weight.detach()))

    def test_validation_does_not_update_parameters(self):
        before = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        result = validate_one_epoch(
            self.model, self.loader, fake_margin_loss, "cpu", fake_capsule_lengths
        )
        self.assertEqual(result["sample_count"], 4)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(before[key], value))

    def test_model_must_return_capsule_vectors_not_scores(self):
        class WrongShapeModel(nn.Module):
            def forward(self, images):
                return torch.zeros(images.shape[0], 65)

        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        with self.assertRaisesRegex(ValueError, r"\[N,65,16\]"):
            train_one_epoch(
                WrongShapeModel(), self.loader, optimizer, fake_margin_loss, "cpu",
                fake_capsule_lengths
            )

    def test_invalid_class_id_is_rejected(self):
        bad_loader = [(self.images, torch.tensor([0, 1, 2, 65]))]
        with self.assertRaisesRegex(ValueError, "0..64"):
            validate_one_epoch(
                self.model, bad_loader, fake_margin_loss, "cpu", fake_capsule_lengths
            )

    def test_empty_dataloader_is_rejected(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        with self.assertRaisesRegex(ValueError, "không có mẫu"):
            train_one_epoch(
                self.model, [], optimizer, fake_margin_loss, "cpu", fake_capsule_lengths
            )


    def test_uneven_validation_batches_use_sample_weighting(self):
        """Batch 3+1 phải cùng loss và accuracy với batch 4."""
        uneven = [
            (self.images[:3], self.class_ids[:3]),
            (self.images[3:], self.class_ids[3:]),
        ]
        expected = validate_one_epoch(
            self.model, self.loader, fake_margin_loss, "cpu", fake_capsule_lengths
        )
        actual = validate_one_epoch(
            self.model, uneven, fake_margin_loss, "cpu", fake_capsule_lengths
        )
        self.assertAlmostEqual(actual["loss"], expected["loss"], places=6)
        self.assertEqual(actual["all_label_accuracy"], expected["all_label_accuracy"])

    def test_rejects_empty_batch_and_nonfinite_loss(self):
        """Lỗi ở batch hoặc loss phải được phát hiện ngay trong epoch."""
        with self.assertRaises(ValueError):
            validate_one_epoch(
                self.model, [(self.images[:0], self.class_ids[:0])],
                fake_margin_loss, "cpu", fake_capsule_lengths,
            )
        with self.assertRaises(FloatingPointError):
            validate_one_epoch(
                self.model, self.loader, lambda scores, ids: scores.sum() * float("nan"),
                "cpu", fake_capsule_lengths,
            )


if __name__ == "__main__":
    unittest.main()
