"""Structural and syntax gates for the lightweight Windows-evidence Kaggle notebook."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments" / "e1" / "E1_Train_120k_Kaggle_Windows_Evidence.ipynb"


class WindowsAcceptanceNotebookTests(unittest.TestCase):
    def test_notebook_json_and_code_cell_syntax(self):
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(notebook)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                compile(cell.source, f"{NOTEBOOK.name}:cell-{index}", "exec")
                self.assertEqual(cell.outputs, [])
                self.assertIsNone(cell.execution_count)

    def test_training_is_opt_in_and_full_dataset_scans_are_not_reintroduced(self):
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        self.assertIn("RUN_TRAINING = False", code)
        self.assertIn("load_windows_accepted_training_inputs", code)
        self.assertIn("--windows-acceptance-evidence", code)
        self.assertNotIn("verify_completed_dataset(", code)
        self.assertNotIn("e0_bundle(", code)
        self.assertNotIn("INPUT_ROOT.rglob", code)
        self.assertNotIn("full_generation", code)
        self.assertIn("probe_checkpoint_sink(", code)
        self.assertIn("publish_snapshot_round_trip(", code)
        self.assertIn("api.dataset_metadata(handle", code)
        self.assertIn("api.dataset_status(handle)", code)
        self.assertIn("state_info=sink_state_info", code)
        self.assertIn("download_latest_snapshot(", code)
        self.assertIn("force_download=True", code)
        self.assertNotIn("api.dataset_view(", code)
        self.assertNotIn("/versions/", code)
        self.assertIn("TRAINING_MODE == \"new\"", code)
        self.assertIn("TRAINING_MODE = \"new\"  # new or resume", code)
        self.assertIn("WINDOWS_ACCEPTANCE_REUSED", code)
        self.assertIn("NOT VERIFIED", code)
        self.assertIn("515/515", "\n".join(cell.source for cell in notebook.cells))

    def test_notebook_has_no_stale_v7_source_pin_and_preserves_fixed_input_paths(self):
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        self.assertRegex(code, r'SOURCE_MANIFEST_SHA256 = "[0-9a-f]{64}"')
        self.assertRegex(code, r'SOURCE_ZIP_SHA256 = "[0-9a-f]{64}"')
        self.assertNotIn("e5a51ed070f67fb21b15e4b0cc78cd3d3a83473769acb68cd4480295ec967484", code)
        self.assertIn("e1-capsnet-source", code)
        self.assertIn("e1-owner-approval/approval.json", code)
        self.assertIn("e0-capsnet-validation", code)
        self.assertIn("e1-capsnet-checkpoints", code)
        self.assertIn("writer_disjoint_verified=false", "\n".join(cell.source for cell in notebook.cells))


if __name__ == "__main__":
    unittest.main()
