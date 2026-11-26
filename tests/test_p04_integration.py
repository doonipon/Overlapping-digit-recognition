"""Kiểm thử notebook và smoke/resume khi có CapsNet và Margin Loss."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from overlap_digits.data.dataset import write_dataset_artifacts
from overlap_digits.data.generator import generate_synthetic_sample
from overlap_digits.data.splits import build_mnist_source_split_registry
from overlap_digits.training.data import prepare_datasets

from overlap_digits.training import fit
from overlap_digits.training.diagnostics import smoke_test

try:
    from overlap_digits.losses import MarginLoss
    from overlap_digits.models import CapsNet, capsule_lengths
except ModuleNotFoundError as exc:
    if exc.name not in {"overlap_digits.losses", "overlap_digits.models"}:
        raise
    CapsNet = None


class DataPipelineTests(unittest.TestCase):
    def test_p02_manifest_to_batch(self):
        """Đọc bundle do P02 xuất và phát hiện ảnh thiếu trước khi huấn luyện."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            labels = [index % 10 for index in range(60_000)]
            registry = build_mnist_source_split_registry(labels, labels[:10_000], seed=42)
            registry_path = root / "registry.json"
            registry_path.write_text(json.dumps(registry), encoding="utf-8")
            fixture = np.pad(np.ones((10, 9), dtype=np.float32), ((9, 9), (9, 10)))
            records = []
            for split in ("train", "val", "test"):
                source = registry[split][0]
                image, row = generate_synthetic_sample(
                    {source: (fixture, 3)}, [source], sample_id=f"{split}-fixture",
                    split=split, seed=42,
                )
                row.update(label_status="verified", image_path=f"{split}.png")
                records.append(row)
                # File test chỉ có trong manifest để xác minh nó không được mở.
                if split != "test":
                    Image.fromarray(np.rint(image[0] * 255).astype(np.uint8)).save(root / row["image_path"])
            config = Path(__file__).resolve().parents[1] / "configs/mnist_generator_v1.json"
            write_dataset_artifacts(records, root, config)
            manifest = root / "manifest.jsonl"
            datasets, evidence = prepare_datasets([manifest], registry_path)
            batch, targets = next(iter(DataLoader(datasets["train"], batch_size=2)))
            self.assertEqual(list(batch.shape), [1, 1, 36, 36])
            self.assertEqual(batch.dtype, torch.float32)
            self.assertEqual(targets.tolist(), [3])
            self.assertTrue(bool(((0 <= batch) & (batch <= 1)).all()))
            self.assertEqual(set(datasets), {"train", "val"})
            self.assertEqual(evidence["manifest_hash"], hashlib.sha256(manifest.read_bytes()).hexdigest())
            (root / "val.png").unlink()
            with self.assertRaises(FileNotFoundError):
                prepare_datasets([manifest], registry_path)


class NotebookTests(unittest.TestCase):
    def test_notebook_cells_compile(self):
        """Kiểm tra định dạng notebook và cú pháp từng cell trên checkout local."""
        path = Path(__file__).resolve().parents[1] / "notebooks/p04_training_colab.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(cells), 6)
        for cell in cells:
            compile("".join(cell["source"]), f"{path.name}:{cell['id']}", "exec")


@unittest.skipIf(CapsNet is None, "Requires integrated P03 CapsNet and PR #30 MarginLoss")
class CapsNetIntegrationTests(unittest.TestCase):
    def test_smoke_and_resume_with_capsnet(self):
        """Dùng tensor fixture để kiểm tra gradient, Adam, epoch và best khi accuracy hòa."""
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as folder:
            threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, threads)
            torch.set_num_threads(2)
            torch.manual_seed(42)
            directory = Path(folder)
            model = CapsNet()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            batch = torch.rand(2, 1, 36, 36), torch.tensor([3, 37])
            criterion = MarginLoss()
            smoke = smoke_test(model, optimizer, criterion, capsule_lengths, batch, "cpu")
            self.assertEqual(smoke["shapes"][0], {"capsules": [2, 65, 16], "scores": [2, 65]})
            self.assertTrue(smoke["validation_unchanged"])

            # Nhãn fixture tách riêng khỏi train, kỳ vọng hai lần đều sai.
            validation = [(torch.zeros(1, 1, 36, 36), torch.tensor([64]))]
            metadata = {
                "seed": 42, "run_id": "capsnet-fixture", "code_commit": "a" * 40,
                "config": {"lr": 0.001}, "preprocessing": {"version": "fixture"},
                "input_size": [1, 36, 36], "dataset_version": "tensor-fixture",
                "manifest_hash": "b" * 64, "class_mapping_version": "c" * 40,
            }
            options = {
                "train_loader": [batch], "validation_loader": validation,
                "loss_fn": criterion, "capsule_lengths_fn": capsule_lengths,
                "device": "cpu", "checkpoint_dir": directory, "checkpoint_metadata": metadata,
            }
            first = fit(model=model, optimizer=optimizer, epochs=1, **options)
            best_bytes = first["best_checkpoint"].read_bytes()
            replacement = CapsNet()
            replacement_optimizer = torch.optim.Adam(replacement.parameters(), lr=0.01)
            saved = torch.load(first["last_checkpoint"], weights_only=True)
            restored_epochs = []

            def verify_restore(restored):
                torch.testing.assert_close(replacement.state_dict(), saved["model_state"], rtol=0, atol=0)
                actual = replacement_optimizer.state_dict()
                self.assertEqual(actual["param_groups"], saved["optimizer_state"]["param_groups"])
                torch.testing.assert_close(actual["state"], saved["optimizer_state"]["state"], rtol=0, atol=0)
                for field in (*metadata, "epoch", "best_epoch", "history", "best_val_all_label_accuracy"):
                    self.assertEqual(restored[field], saved[field])
                restored_epochs.append(restored["epoch"])

            resumed = fit(
                model=replacement, optimizer=replacement_optimizer, epochs=2,
                resume_from=first["last_checkpoint"], on_restore=verify_restore, **options,
            )
            self.assertEqual(restored_epochs, [1])
            self.assertEqual(resumed["full_history"][:1], saved["history"])
            self.assertEqual([row["epoch"] for row in resumed["history"]], [2])
            self.assertEqual([row["epoch"] for row in resumed["full_history"]], [1, 2])
            self.assertFalse(resumed["history"][0]["is_best"])
            self.assertEqual(best_bytes, resumed["best_checkpoint"].read_bytes())
            self.assertTrue(any(
                not torch.equal(value, saved["model_state"][key])
                for key, value in replacement.state_dict().items()
            ))
