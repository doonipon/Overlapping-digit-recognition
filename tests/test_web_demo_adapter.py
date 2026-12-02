"""Fixtures của cầu nối UI; không phải accuracy hoặc checkpoint E0 thật."""
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from overlap_digits.web_demo import DemoController, REAL_NOTICE, build_demo, main
from overlap_digits.web_demo_adapter import (
    DemoConfigurationError, E0GradioAdapter,
)


class RealAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = self.root / "fixture.png"
        Image.new("L", (40, 40), 127).save(self.image)

    def test_factory_reuses_config_gate_and_e0_factory_once(self):
        session = Mock()
        config = {"fixture": "unit test only"}
        with patch("overlap_digits.predict._read_real_config", return_value=config) as read:
            with patch("overlap_digits.e0_adapter.ExperimentalE0Session.from_e0_checkpoint",
                       return_value=session) as load:
                adapter = E0GradioAdapter.from_paths(self.root / "best.pt", self.root / "global.json")
        read.assert_called_once_with(str(self.root / "global.json"))
        load.assert_called_once_with(self.root / "best.pt", preprocessing_config=config)
        self.assertIs(adapter._session, session)
        self.assertFalse(adapter.is_mock)

    def test_real_config_hash_failure_stops_before_checkpoint(self):
        config = self.root / "wrong.json"
        config.write_text("{}", encoding="utf-8")
        before = config.read_bytes()
        with patch("overlap_digits.e0_adapter.ExperimentalE0Session.from_e0_checkpoint") as load:
            with self.assertRaises(DemoConfigurationError):
                E0GradioAdapter.from_paths(self.root / "best.pt", config)
        load.assert_not_called()
        self.assertEqual(config.read_bytes(), before)

    def test_checkpoint_failure_is_safe_and_does_not_fallback(self):
        from overlap_digits.inference import InferenceError
        with patch("overlap_digits.predict._read_real_config", return_value={}):
            with patch("overlap_digits.e0_adapter.ExperimentalE0Session.from_e0_checkpoint",
                       side_effect=InferenceError("sensitive/checkpoint.pt")):
                with self.assertRaises(DemoConfigurationError) as caught:
                    E0GradioAdapter.from_paths(self.root / "best.pt", self.root / "config.json")
        self.assertNotIn("sensitive", str(caught.exception))

    def test_original_path_only_and_three_label_shapes(self):
        session = Mock()
        adapter = E0GradioAdapter(session)
        before = self.image.read_bytes()
        for labels in ([3], [3, 8], [3, 3]):
            response = {"status": "ok", "prediction": {"labels": labels}, "error": None}
            with self.subTest(labels=labels), patch("overlap_digits.inference.predict_request",
                                                   return_value=response) as request:
                image, result, status = DemoController(adapter).predict(self.image)
                request.assert_called_once_with(session, self.image, input_mode="real-image")
                self.assertIsNotNone(image)
                self.assertEqual(result, str(labels))
                self.assertEqual(status, REAL_NOTICE)
                self.assertNotIn("MOCK", result)
                returned = adapter.predict(self.image)
                self.assertIsNot(returned, labels)
                self.assertEqual(labels, response["prediction"]["labels"])
        self.assertEqual(self.image.read_bytes(), before)

    def test_error_and_blocked_clear_previous_result_without_leaking_details(self):
        adapter = E0GradioAdapter(Mock())
        controller = DemoController(adapter)
        for state in ("error", "blocked"):
            responses = [
                {"status": "ok", "prediction": {"labels": [3, 3]}, "error": None},
                {"status": state, "prediction": None, "error": {"message": "secret/path"}},
            ]
            with self.subTest(state=state), patch("overlap_digits.inference.predict_request",
                                                  side_effect=responses):
                self.assertEqual(controller.predict(self.image)[1], "[3, 3]")
                image, result, status = controller.predict(self.image)
                self.assertIsNone(image)
                self.assertEqual(result, "")
                self.assertTrue(status)
                self.assertNotIn("secret", status)

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio UI dependency not installed")
    def test_real_ui_has_real_notice_and_preserves_six_event_contract(self):
        demo = build_demo(E0GradioAdapter(Mock()))
        try:
            config = demo.get_config_file()
            components = {c.get("props", {}).get("elem_id"): c.get("props", {})
                          for c in config["components"]}
            self.assertIn(REAL_NOTICE, components["mode-notice"]["value"])
            self.assertEqual(components["prediction-result"]["label"], "Kết quả (REAL CPU)")
            self.assertNotIn("MOCK", components["demo-footer"]["value"])
            self.assertEqual(len(config["dependencies"]), 6)
        finally:
            demo.close()

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio UI dependency not installed")
    def test_real_cli_loads_once_before_launch(self):
        adapter = Mock(is_mock=False)
        with patch("overlap_digits.web_demo.E0GradioAdapter.from_paths", return_value=adapter) as load:
            with patch("overlap_digits.web_demo.build_demo") as build:
                main(["--mode", "real", "--checkpoint", "best.pt", "--real-config", "global.json"])
        load.assert_called_once_with(Path("best.pt"), Path("global.json"))
        build.assert_called_once_with(adapter)
        self.assertFalse(build.return_value.launch.call_args.kwargs["share"])

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio UI dependency not installed")
    def test_mock_default_does_not_load_real_and_rejects_real_arguments(self):
        with patch("overlap_digits.web_demo.E0GradioAdapter.from_paths") as load:
            with patch("overlap_digits.web_demo.build_demo") as build:
                main([])
            self.assertTrue(build.call_args.args[0].is_mock)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                main(["--checkpoint", "best.pt"])
            self.assertEqual(caught.exception.code, 2)
        load.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio UI dependency not installed")
    def test_startup_failures_do_not_launch_mock_or_server(self):
        for args in (["--mode", "real"], ["--mode", "real", "--checkpoint", "best.pt"]):
            with patch("overlap_digits.web_demo.build_demo") as build:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    main(args)
                self.assertEqual(caught.exception.code, 2)
                build.assert_not_called()
        with patch("overlap_digits.web_demo.E0GradioAdapter.from_paths",
                   side_effect=DemoConfigurationError("invalid artifact")):
            with patch("overlap_digits.web_demo.build_demo") as build:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    main(["--mode", "real", "--checkpoint", "best.pt", "--real-config", "global.json"])
                self.assertEqual(caught.exception.code, 2)
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
