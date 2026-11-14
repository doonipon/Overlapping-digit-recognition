import ast
import hashlib
import json
import subprocess
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/p01_colab_acceptance.ipynb"


class ColabAcceptanceTests(unittest.TestCase):
    def setUp(self):
        notebook = json.loads(NOTEBOOK.read_bytes())
        tree = ast.parse("".join(notebook["cells"][1]["source"]))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.ns = dict(ast=ast, hashlib=hashlib, json=json, traceback=traceback, Path=Path)
        import os
        import re
        import base64
        import urllib.request
        self.ns.update(os=os, re=re, base64=base64, urllib=urllib, redactions=[])
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), self.ns)
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in {"HEAD", "MAPPING", "REPO", "NOTEBOOK_SHA256"}:
                    self.ns[name] = ast.literal_eval(node.value)

    def test_pinned_bytes_and_single_mount(self):
        raw = subprocess.check_output(
            ["git", "show", f"{self.ns['HEAD']}:notebooks/explore_data.ipynb"], cwd=ROOT
        )
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.ns["NOTEBOOK_SHA256"])
        source = "".join(json.loads(raw)["cells"][15]["source"])
        code = self.ns["compile_pilot_cell"](source, 15)
        self.assertNotIn("mount", code.co_names)
        self.assertIn("copytree", code.co_names)

    def test_preflight_rejects_missing_secret_and_wrong_account(self):
        secret = Mock(side_effect=PermissionError("Secret not authorized"))
        self.ns["userdata"] = Mock(get=secret)
        with self.assertRaisesRegex(PermissionError, "Secret not authorized"):
            self.ns["download_notebook"]()
        secret.side_effect = None
        secret.return_value = "test-only"
        response = Mock()
        response.__enter__ = Mock(return_value=Mock(read=lambda: b'{"login":"wrong"}'))
        response.__exit__ = Mock(return_value=False)
        with patch("urllib.request.urlopen", return_value=response) as request:
            with self.assertRaisesRegex(RuntimeError, "doonipon"):
                self.ns["download_notebook"]()
        self.assertEqual(request.call_count, 1)

    def test_diagnostic_preserves_type_and_redacts(self):
        class MessageError(Exception):
            pass

        try:
            raise MessageError("credential propagation failed; token=test-only https://example.org/?code=hidden")
        except MessageError as error:
            details = self.ns["failure_details"](error, "Drive authorization", ["test-only"])
        self.assertEqual(details["error_type"], "MessageError")
        self.assertEqual(details["stage"], "Drive authorization")
        self.assertIn("credential propagation failed", details["message"])
        self.assertNotIn("test-only", str(details))
        self.assertNotIn("hidden", str(details))
        self.assertTrue(details["frames"])

    def test_mount_requires_mounted_filesystem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "MyDrive").mkdir()
            self.assertFalse(self.ns["mounted_drive"](root))
            with patch("os.path.ismount", return_value=True):
                self.assertTrue(self.ns["mounted_drive"](root))

    def test_two_sessions_and_first_session_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / name for name in ("local", "first", "second")]
            for folder in paths:
                (folder / "images").mkdir(parents=True)
                for i in range(130):
                    (folder / "images" / f"{i}.png").write_bytes(str(i).encode())
                for name in ("manifest_pilot.jsonl", "reproducibility_config.json"):
                    (folder / name).write_text("{}", encoding="utf8")
            local, first, second = paths
            verify = self.ns["verify_session"]
            baseline = verify(local, first)
            self.assertEqual(len(baseline["sha256"]), 132)
            with self.assertRaisesRegex(RuntimeError, "reused"):
                verify(local, first, baseline)
            verify(local, second, baseline)
            (first / "images/0.png").write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "First Drive session changed"):
                verify(local, second, baseline)
            (second / "images/0.png").write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "checksums differ"):
                verify(local, second)
