"""Kiểm thử điều phối nhiều epoch, chọn best và tiếp tục resume bằng dữ liệu giả."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from overlap_digits.training.runner import fit


def fake_capsule_lengths(capsules):
    """Mô phỏng phép lấy độ dài capsule từ P03."""
    return torch.linalg.vector_norm(capsules, dim=-1)


class FakeCapsNet(nn.Module):
    """Mô hình nhỏ tạo tensor capsule đúng shape để kiểm thử P04."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1, 65 * 16)

    def forward(self, images):
        values = images.mean(dim=(1, 2, 3)).unsqueeze(1)
        return self.projection(values).reshape(-1, 65, 16)


def fake_margin_loss(scores, class_ids):
    """Loss khả vi giả lập, không thay thế Margin Loss chính thức."""
    targets = torch.nn.functional.one_hot(class_ids, num_classes=65).to(scores.dtype)
    return ((scores - targets) ** 2).mean()


class TrainingRunnerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.model = FakeCapsNet()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.images = torch.rand(4, 1, 36, 36)
        self.labels = torch.tensor([3, 37, 42, 64], dtype=torch.long)
        self.loader = [(self.images, self.labels)]
        self.metadata = {
            "seed": 42,
            "run_id": "mock-run",
            "code_commit": "a" * 40,
            "config": {"batch_size": 4},
            "preprocessing": {"scale": "0..1"},
            "input_size": [1, 36, 36],
            "dataset_version": "mock-v1",
            "manifest_hash": "b" * 64,
            "class_mapping_version": "c" * 40,
        }

    def test_fit_saves_best_and_last_and_resume_continues_next_epoch(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            result = fit(
                model=self.model,
                train_loader=self.loader,
                validation_loader=self.loader,
                optimizer=self.optimizer,
                loss_fn=fake_margin_loss,
                capsule_lengths_fn=fake_capsule_lengths,
                device="cpu",
                epochs=1,
                checkpoint_dir=temporary_dir,
                checkpoint_metadata=self.metadata,
            )
            self.assertEqual(result["last_completed_epoch"], 1)
            self.assertTrue(Path(result["last_checkpoint"]).is_file())
            self.assertTrue(Path(result["best_checkpoint"]).is_file())

            resumed_model = FakeCapsNet()
            resumed_optimizer = torch.optim.Adam(resumed_model.parameters(), lr=0.5)
            resumed = fit(
                model=resumed_model,
                train_loader=self.loader,
                validation_loader=self.loader,
                optimizer=resumed_optimizer,
                loss_fn=fake_margin_loss,
                capsule_lengths_fn=fake_capsule_lengths,
                device="cpu",
                epochs=2,
                checkpoint_dir=temporary_dir,
                checkpoint_metadata=self.metadata,
                resume_from=result["last_checkpoint"],
            )
            self.assertEqual(resumed["last_completed_epoch"], 2)
            self.assertEqual([row["epoch"] for row in resumed["history"]], [2])
            # Best checkpoint cũ vẫn phải được trả về nếu epoch mới không tốt hơn.
            self.assertEqual(
                Path(resumed["best_checkpoint"]),
                Path(temporary_dir) / "best.pt",
            )
            self.assertTrue(Path(resumed["best_checkpoint"]).is_file())
            self.assertEqual(resumed_optimizer.param_groups[0]["lr"], 0.001)

    def test_fit_requires_complete_checkpoint_metadata(self):
        with self.assertRaisesRegex(ValueError, "thiếu trường"):
            fit(
                model=self.model,
                train_loader=self.loader,
                validation_loader=self.loader,
                optimizer=self.optimizer,
                loss_fn=fake_margin_loss,
                capsule_lengths_fn=fake_capsule_lengths,
                device="cpu",
                epochs=1,
                checkpoint_dir="unused",
                checkpoint_metadata={"seed": 42},
            )


if __name__ == "__main__":
    unittest.main()
