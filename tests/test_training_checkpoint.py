"""Kiểm thử checkpoint v1, lưu best/last và khôi phục resume."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from overlap_digits.training.checkpoint import (
    create_checkpoint,
    load_checkpoint,
    load_model_for_inference,
    save_epoch_checkpoints,
    validate_checkpoint,
    validate_inference_metadata,
)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = nn.Linear(3, 2)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.metadata = {
            "epoch": 2,
            "seed": 42,
            "best_val_all_label_accuracy": 0.75,
            "run_id": "test-run-001",
            "code_commit": "a" * 40,
            "config": {"batch_size": 32, "learning_rate": 0.001},
            "preprocessing": {"grayscale": True, "normalization": "0..1"},
            "input_size": [1, 36, 36],
            "dataset_version": "pilot-v1",
            "manifest_hash": "b" * 64,
            "class_mapping_version": "c" * 40,
        }

    def _make_checkpoint(self):
        return create_checkpoint(
            model=self.model, optimizer=self.optimizer, **self.metadata
        )

    def test_checkpoint_contains_required_p01_v1_fields(self):
        checkpoint = self._make_checkpoint()
        checked = validate_checkpoint(checkpoint)
        self.assertEqual(checked["checkpoint_version"], "1")
        self.assertEqual(checked["input_size"], [1, 36, 36])
        self.assertEqual(checked["epoch"], 2)

    def test_invalid_checkpoint_metadata_is_rejected(self):
        checkpoint = self._make_checkpoint()
        checkpoint["manifest_hash"] = "not-a-sha"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_checkpoint(checkpoint)

    def test_resume_checks_run_id_and_commit_before_mutating_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_epoch_checkpoints(self._make_checkpoint(), directory, is_best=False)["last"]
            model = nn.Linear(3, 2)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            expected = {key: self.metadata[key] for key in ("run_id", "code_commit")}
            before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
            for field, invalid in (("run_id", "other"), ("code_commit", "f" * 40),
                                   ("unknown", "value")):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    load_checkpoint(path, model=model, optimizer=optimizer,
                                    expected_metadata={**expected, field: invalid})
                self.assertTrue(all(torch.equal(value, before[key]) for key, value in model.state_dict().items()))
            self.assertEqual(load_checkpoint(path, model=model, optimizer=optimizer,
                                             expected_metadata=expected)["epoch"], 2)

    def test_save_last_and_best_checkpoint(self):
        checkpoint = self._make_checkpoint()
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            first = save_epoch_checkpoints(checkpoint, directory, is_best=True)
            second = save_epoch_checkpoints(checkpoint, directory, is_best=False)
            self.assertTrue(first["last"].is_file())
            self.assertTrue(first["best"].is_file())
            self.assertTrue(second["last"].is_file())
            self.assertFalse("best" in second)

    def test_resume_restores_model_optimizer_and_epoch_metadata(self):
        checkpoint = self._make_checkpoint()
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "last.pt"
            save_epoch_checkpoints(checkpoint, temporary_dir, is_best=False)
            expected = {
                "config": self.metadata["config"],
                "preprocessing": self.metadata["preprocessing"],
                "input_size": self.metadata["input_size"],
                "dataset_version": self.metadata["dataset_version"],
                "manifest_hash": self.metadata["manifest_hash"],
                "class_mapping_version": self.metadata["class_mapping_version"],
                "seed": self.metadata["seed"],
            }

            restored_model = nn.Linear(3, 2)
            restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=0.5)
            loaded = load_checkpoint(
                path,
                model=restored_model,
                optimizer=restored_optimizer,
                expected_metadata=expected,
            )
            for key, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(value, restored_model.state_dict()[key]))
            self.assertEqual(loaded["epoch"] + 1, 3)
            self.assertEqual(restored_optimizer.param_groups[0]["lr"], 0.001)


    def test_inference_metadata_accepts_matching_mapping_size_and_preprocessing(self):
        checkpoint = self._make_checkpoint()
        checked = validate_inference_metadata(
            checkpoint,
            class_mapping_version=self.metadata["class_mapping_version"],
            input_size=[1, 36, 36],
            preprocessing=self.metadata["preprocessing"],
        )
        self.assertEqual(checked["dataset_version"], "pilot-v1")

    def test_inference_metadata_rejects_wrong_mapping_size_or_preprocessing(self):
        checkpoint = self._make_checkpoint()
        with self.assertRaisesRegex(ValueError, "class_mapping_version"):
            validate_inference_metadata(
                checkpoint,
                class_mapping_version="d" * 40,
                input_size=[1, 36, 36],
                preprocessing=self.metadata["preprocessing"],
            )
        with self.assertRaisesRegex(ValueError, "input_size"):
            validate_inference_metadata(
                checkpoint,
                class_mapping_version=self.metadata["class_mapping_version"],
                input_size=[1, 28, 28],
                preprocessing=self.metadata["preprocessing"],
            )
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            validate_inference_metadata(
                checkpoint,
                class_mapping_version=self.metadata["class_mapping_version"],
                input_size=[1, 36, 36],
                preprocessing={"normalization": "different"},
            )

    def test_inference_loader_restores_weights_and_sets_eval_mode(self):
        checkpoint = self._make_checkpoint()
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = save_epoch_checkpoints(
                checkpoint, temporary_dir, is_best=True
            )["best"]
            inference_model = nn.Linear(3, 2)
            loaded = load_model_for_inference(
                path,
                model=inference_model,
                device="cpu",
                class_mapping_version=self.metadata["class_mapping_version"],
                input_size=[1, 36, 36],
                preprocessing=self.metadata["preprocessing"],
            )
            self.assertEqual(loaded["epoch"], 2)
            self.assertFalse(inference_model.training)
            for key, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(value, inference_model.state_dict()[key]))

    def test_resume_rejects_manifest_or_config_mismatch(self):
        checkpoint = self._make_checkpoint()
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = save_epoch_checkpoints(
                checkpoint, temporary_dir, is_best=False
            )["last"]
            wrong = {"manifest_hash": "d" * 64}
            with self.assertRaisesRegex(ValueError, "manifest_hash"):
                load_checkpoint(
                    path,
                    model=nn.Linear(3, 2),
                    optimizer=torch.optim.Adam(nn.Linear(3, 2).parameters()),
                    expected_metadata=wrong,
                )


if __name__ == "__main__":
    unittest.main()
