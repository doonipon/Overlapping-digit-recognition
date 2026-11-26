"""Kiểm thử điều phối nhiều epoch, chọn best và tiếp tục resume bằng dữ liệu giả."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from overlap_digits.training.checkpoint import _atomic_torch_save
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


    def test_resume_recovers_best_after_interrupted_write(self):
        """Last phải đủ để tái tạo best nếu ghi best bị ngắt ở epoch đầu."""
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            options = {
                "model": self.model, "optimizer": self.optimizer,
                "train_loader": self.loader, "validation_loader": self.loader,
                "loss_fn": fake_margin_loss, "capsule_lengths_fn": fake_capsule_lengths,
                "device": "cpu", "epochs": 1, "checkpoint_dir": directory,
                "checkpoint_metadata": self.metadata,
            }

            def interrupt_best(checkpoint, path):
                if path.name == "best.pt":
                    raise OSError("Interrupted best write")
                return _atomic_torch_save(checkpoint, path)

            with patch("overlap_digits.training.checkpoint._atomic_torch_save", side_effect=interrupt_best):
                with self.assertRaisesRegex(OSError, "Interrupted best write"):
                    fit(**options)
            self.assertFalse((directory / "best.pt").exists())

            result = fit(resume_from=directory / "last.pt", **options)
            self.assertEqual(result["last_completed_epoch"], 1)
            self.assertEqual(result["history"], [])
            recovered = torch.load(result["best_checkpoint"], weights_only=True)
            self.assertEqual(recovered["epoch"], 1)
            self.assertEqual(recovered["best_val_all_label_accuracy"], result["best_val_all_label_accuracy"])


    def test_failed_last_write_keeps_both_previous_checkpoints(self):
        """Lỗi khi ghi last phải giữ nguyên cặp checkpoint trước đó."""
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            options = {
                "model": self.model, "optimizer": self.optimizer,
                "train_loader": self.loader, "validation_loader": self.loader,
                "loss_fn": fake_margin_loss, "capsule_lengths_fn": fake_capsule_lengths,
                "device": "cpu", "checkpoint_dir": directory, "checkpoint_metadata": self.metadata,
            }
            fit(epochs=1, **options)
            last, best = directory / "last.pt", directory / "best.pt"
            previous = last.read_bytes(), best.read_bytes()
            with patch("overlap_digits.training.checkpoint.torch.save", side_effect=OSError("Disk full")):
                with self.assertRaisesRegex(OSError, "Disk full"):
                    fit(epochs=2, resume_from=last, **options)
            self.assertEqual(previous, (last.read_bytes(), best.read_bytes()))
            self.assertEqual(sorted(item.name for item in directory.iterdir()), ["best.pt", "last.pt"])

    def test_resume_rejects_mismatched_best_without_modifying_files(self):
        """Best thuộc run khác phải bị từ chối ngay cả khi cùng accuracy."""
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            options = {
                "model": self.model, "optimizer": self.optimizer,
                "train_loader": self.loader, "validation_loader": self.loader,
                "loss_fn": fake_margin_loss, "capsule_lengths_fn": fake_capsule_lengths,
                "device": "cpu", "checkpoint_dir": directory, "checkpoint_metadata": self.metadata,
            }
            fit(epochs=1, **options)
            last, best = directory / "last.pt", directory / "best.pt"
            payload = torch.load(best, weights_only=True)
            payload["run_id"] = "another-run"
            torch.save(payload, best)
            previous = last.read_bytes(), best.read_bytes()
            with self.assertRaisesRegex(ValueError, "run_id"):
                fit(epochs=2, resume_from=last, **options)
            self.assertEqual(previous, (last.read_bytes(), best.read_bytes()))
            best.write_bytes(b"broken checkpoint")
            with self.assertRaisesRegex(ValueError, "Cannot read checkpoint best"):
                fit(epochs=2, resume_from=last, **options)



if __name__ == "__main__":
    unittest.main()
