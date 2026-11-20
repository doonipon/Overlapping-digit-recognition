"""Offline contract tests for the P02 pilot notebook and package integration."""
import ast
import contextlib
import io
import os
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from overlap_digits.data.generator import GeneratorConfig, generate_synthetic_sample
from overlap_digits.data.manifest import validate_manifest_record

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "explore_data.ipynb"
NOTEBOOK = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def cell_source(index):
    return "".join(NOTEBOOK["cells"][index]["source"])


class PilotNotebookContractTests(unittest.TestCase):
    def test_all_code_cells_are_valid_python(self):
        for index, cell in enumerate(NOTEBOOK["cells"]):
            if cell["cell_type"] == "code":
                with self.subTest(cell=index):
                    ast.parse(cell_source(index))

    def test_colab_badge_targets_p02_branch(self):
        badge = "".join(NOTEBOOK["cells"][0]["source"])
        self.assertIn("blob/feat%2Fp02-integrated-registry/notebooks/explore_data.ipynb", badge)
        self.assertNotIn("blob/feat%2Fp01-data-pilot/notebooks/explore_data.ipynb", badge)

    def test_notebook_imports_official_generator_and_manifest(self):
        generator_cell = cell_source(8)
        manifest_cell = cell_source(10)
        pilot_cell = cell_source(11)
        self.assertIn("from overlap_digits.data.generator import", generator_cell)
        self.assertIn("generate_synthetic_sample", generator_cell)
        self.assertIn("reconstruct_synthetic_sample", generator_cell)
        self.assertIn("from overlap_digits.data.manifest import", manifest_cell)
        self.assertIn("validate_manifest_record", manifest_cell)
        self.assertIn("write_manifest_jsonl", manifest_cell)
        self.assertIn("return generate_synthetic_sample(", pilot_cell)
        self.assertNotIn("def generate_image_and_record", pilot_cell)

    def test_notebook_uses_source_first_registry(self):
        split_cell = cell_source(6)
        pilot_cell = cell_source(11)
        self.assertIn("build_mnist_source_split_registry", split_cell)
        self.assertIn("source_split_registry_fingerprint", split_cell)
        self.assertIn("assert_source_membership", pilot_cell)
        self.assertIn("split_registry=source_split_registry", pilot_cell)

    def test_notebook_records_independent_reconstruction_hashes(self):
        reconstruction_cell = cell_source(15)
        self.assertIn("verify_reconstruction", reconstruction_cell)
        self.assertIn("reconstruction_source_lookup", reconstruction_cell)
        self.assertIn("reconstruction_evidence.jsonl", reconstruction_cell)
        self.assertIn('assert all(item["matches"] for item in reconstruction_evidence)', reconstruction_cell)
        self.assertIn("dirs_exist_ok=True", reconstruction_cell)

    def test_notebook_exports_split_leakage_dataset_and_stability_reports(self):
        reconstruction_cell = cell_source(15)
        for artifact in (
            "split_report.json",
            "leakage_report.json",
            "dataset_report.json",
            "stability_report.json",
            "deterministic_replay_evidence.jsonl",
        ):
            with self.subTest(artifact=artifact):
                self.assertIn(artifact, reconstruction_cell)
        self.assertIn("build_mnist_source_split_registry", reconstruction_cell)
        self.assertIn("audit_dataset", reconstruction_cell)
        self.assertIn("generate_synthetic_sample(", reconstruction_cell)
        self.assertIn("deterministic_replay_matches", reconstruction_cell)
        self.assertIn("NOT_EVALUATED", reconstruction_cell)

    def test_generator_records_validate_against_manifest_contract(self):
        config = GeneratorConfig.from_json(str(ROOT / "configs" / "mnist_generator_v1.json"))
        source_a = np.zeros((28, 28), dtype=np.float32)
        source_b = np.zeros((28, 28), dtype=np.float32)
        source_a[4:20, 4:16] = 1
        source_b[4:20, 4:16] = 0.8
        sources = {
            "mnist-train-000100": (source_a, 3),
            "mnist-train-000101": (source_b, 3),
        }
        image, record = generate_synthetic_sample(
            sources, list(sources), sample_id="pilot-test", split="train",
            seed=42, config=config, offsets=[[0, 0], [0, 0]],
        )
        self.assertEqual(image.shape, (1, 36, 36))
        self.assertEqual(record["labels"], [3, 3])
        self.assertEqual(len(set(record["source_ids"])), 2)
        self.assertEqual(validate_manifest_record(record), record)

    def test_storage_cell_saves_images_manifest_and_config(self):
        from overlap_digits.labels import decode_class_id
        from overlap_digits.data.manifest import write_manifest_jsonl

        config_path = ROOT / "configs" / "mnist_generator_v1.json"
        config = GeneratorConfig.from_json(str(config_path))
        records = []
        samples = []
        for class_id in range(65):
            labels = decode_class_id(class_id)
            for repeat in range(2):
                source_lookup = {}
                source_ids = []
                for digit_index, label in enumerate(labels):
                    source_id = f"mnist-train-{class_id * 4 + repeat * 2 + digit_index:06d}"
                    source = np.zeros((28, 28), dtype=np.float32)
                    source[5:23, 8:19] = 0.8
                    source_lookup[source_id] = (source, label)
                    source_ids.append(source_id)
                image, record = generate_synthetic_sample(
                    source_lookup, source_ids, sample_id=str(class_id * 2 + repeat),
                    split="train", seed=class_id * 2 + repeat + 42, config=config,
                )
                records.append(record)
                samples.append((image, record))

        storage = cell_source(13).split("# 4. THỐNG KÊ CHI TIẾT")[0]
        tree = ast.parse(storage)
        namespace = {
            "pilot_dataset": samples,
            "manifest_records": records,
            "GENERATOR_CONFIG": config,
            "GENERATOR_CONFIG_PATH": config_path,
            "validate_manifest_record": validate_manifest_record,
            "write_manifest_jsonl": write_manifest_jsonl,
            "encode_labels": __import__("overlap_digits.labels", fromlist=["encode_labels"]).encode_labels,
            "np": np,
        }
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    exec(compile(tree, "<notebook-storage-cell>", "exec"), namespace)
                output = namespace["OUTPUT_DIR"]
                self.assertEqual(len(list(namespace["IMAGE_DIR"].glob("*.png"))), 130)
                self.assertEqual(len((output / "manifest_pilot.jsonl").read_text(encoding="utf-8").splitlines()), 130)
                self.assertTrue((output / config.config_id).is_file())
                for record in records:
                    self.assertTrue((output / record["image_path"]).is_file())
                    with Image.open(output / record["image_path"]) as image:
                        self.assertEqual(image.mode, "L")
                        self.assertEqual(image.size, (36, 36))
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
