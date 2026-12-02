"""P06-C: ảnh và predictions đều là fixture MOCK, không đo accuracy thật."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from overlap_digits.web_demo import DemoController, MockAdapter, build_demo, MAX_UPLOAD_BYTES, DEMO_CSS


class WebDemoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "input.png"
        Image.new("L", (48, 40), 127).save(self.path)
        self.controller = DemoController(MockAdapter())

    def test_mock_is_explicit_and_original_image_is_unchanged(self):
        before = self.path.read_bytes()
        image, result, status = self.controller.predict(str(self.path))
        self.assertEqual(image.size, (48, 40))
        self.assertIn("MOCK", result)
        self.assertIn("GIẢ", result)
        self.assertIn("[3, 8]", result)
        self.assertIn("không phải", status)
        self.assertEqual(self.path.read_bytes(), before)

    def test_missing_corrupt_and_removed_input_clear_previous_result(self):
        self.controller.predict(self.path)
        corrupt = self.path.with_name("bad.png")
        corrupt.write_bytes(b"invalid PNG fixture")
        for path in (None, "", corrupt, self.path.with_name("missing.png")):
            with self.subTest(path=path):
                image, result, status = self.controller.predict(path)
                self.assertIsNone(image)
                self.assertEqual(result, "")
                self.assertTrue(status)

    def test_preview_and_clear_do_not_call_adapter(self):
        adapter = Mock(is_mock=True)
        controller = DemoController(adapter)
        image, result, _ = controller.preview(self.path)
        self.assertEqual(image.size, (48, 40))
        self.assertEqual(result, "")
        self.assertEqual(controller.preview(None)[:2], (None, ""))
        adapter.predict.assert_not_called()

    def test_adapter_boundary_has_only_image_and_preserves_repeated_digits(self):
        for labels, expected in (([3], "[3]"), ([8, 3], "[3, 8]"), ([3, 3], "[3, 3]")):
            with self.subTest(labels=labels):
                adapter = Mock(is_mock=True)
                adapter.predict.return_value = labels
                controller = DemoController(adapter)
                _, result, _ = controller.predict(self.path)
                adapter.predict.assert_called_once_with(self.path)
                self.assertIn(expected, result)
                self.assertEqual(adapter.predict.return_value, labels)

    def test_adapter_errors_and_invalid_results_clear_prediction(self):
        for output in ([], [1, 2, 3], [True], [10], "3"):
            with self.subTest(output=output):
                adapter = Mock(is_mock=True)
                adapter.predict.return_value = output
                self.assertEqual(DemoController(adapter).predict(self.path)[:2], (None, ""))
        adapter = Mock(is_mock=True)
        adapter.predict.side_effect = FileNotFoundError("sensitive/checkpoint.pt")
        image, result, status = DemoController(adapter).predict(self.path)
        self.assertIsNone(image)
        self.assertEqual(result, "")
        self.assertNotIn("sensitive", status)
        self.assertIn("checkpoint/config", status)

    def test_bad_png_crc_is_reported_not_raised(self):
        damaged = bytearray(self.path.read_bytes())
        position = 8
        while position < len(damaged):
            length = int.from_bytes(damaged[position:position + 4], "big")
            if damaged[position + 4:position + 8] == b"IDAT":
                damaged[position + 8 + length] ^= 1
                break
            position += length + 12
        else:
            self.fail("PNG fixture needs IDAT")
        self.path.write_bytes(damaged)
        self.assertEqual(self.controller.predict(self.path)[:2], (None, ""))

    def test_oversized_upload_is_rejected_before_adapter(self):
        with self.path.open("r+b") as handle:
            handle.truncate(MAX_UPLOAD_BYTES + 1)
        adapter = Mock(is_mock=True)
        image, result, status = DemoController(adapter).predict(self.path)
        self.assertIsNone(image)
        self.assertEqual(result, "")
        self.assertIn("10 MiB", status)
        adapter.predict.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Install requirements-demo.txt for Gradio UI test")
    def test_gradio_build_wires_upload_prediction_and_clear(self):
        demo = build_demo()
        try:
            config = demo.get_config_file()
            self.assertIn("MOCK", str(config))
            ids = {component.get("props", {}).get("elem_id") for component in config["components"]}
            self.assertTrue({"input-card", "result-card", "predict-button", "prediction-result"} <= ids)
            dependencies = config["dependencies"]
            self.assertEqual(len(dependencies), 6)
            for index in (0, 2, 4, 5):
                self.assertFalse(dependencies[index]["queue"])
                self.assertFalse(dependencies[index]["backend_fn"])
                self.assertIn("interactive: false", dependencies[index]["js"])
            for index in (1, 3):
                self.assertEqual(dependencies[index]["trigger_mode"], "multiple")
                self.assertEqual(len(dependencies[index]["outputs"]), 6)
            submit = next(component for component in config["components"]
                          if component.get("props", {}).get("elem_id") == "predict-button")
            self.assertFalse(submit["props"]["interactive"])
            upload = next(component for component in config["components"]
                          if component.get("props", {}).get("elem_id") == "image-upload")
            self.assertTrue(upload["props"]["interactive"])
        finally:
            demo.close()

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Install requirements-demo.txt for Gradio UI test")
    def test_predict_a_change_b_predict_b_and_preview_readiness(self):
        """Backend kết thúc mỗi lượt trả đồng thời ảnh, kết quả và trạng thái nút."""
        b = self.path.with_name("B.png")
        Image.new("L", (48, 40), 200).save(b)
        adapter = Mock(is_mock=True)
        adapter.predict.side_effect = lambda path: [1] if path == self.path else [2]
        demo = build_demo(adapter)
        try:
            preview_ready = next(fn.fn for fn in demo.fns.values()
                                 if fn.fn is not None and fn.fn.__name__ == "preview_ready")
            predict_ready = next(fn.fn for fn in demo.fns.values()
                                 if fn.fn is not None and fn.fn.__name__ == "predict_ready")
            a_result = predict_ready(self.path)
            self.assertIn("[1]", a_result[4])
            b_preview = preview_ready(b)
            self.assertEqual(b_preview[4], "")
            self.assertEqual(b_preview[3].getpixel((0, 0)), 200)
            self.assertTrue(b_preview[1]["interactive"])
            b_result = predict_ready(b)
            self.assertIn("[2]", b_result[4])
            self.assertNotIn("[1]", b_result[4])
            self.assertTrue(b_result[0]["interactive"])
            self.assertTrue(b_result[1]["interactive"])
            invalid = preview_ready(None)
            self.assertFalse(invalid[1]["interactive"])
            self.assertEqual(invalid[3:5], (None, ""))
            invalid_prediction = predict_ready(None)
            self.assertFalse(invalid_prediction[1]["interactive"])
            corrupt = self.path.with_name("corrupt.png")
            corrupt.write_bytes(b"invalid PNG")
            self.assertFalse(predict_ready(corrupt)[1]["interactive"])
            adapter.predict.side_effect = RuntimeError("mock adapter failure")
            failed_prediction = predict_ready(b)
            self.assertTrue(failed_prediction[0]["interactive"])
            self.assertTrue(failed_prediction[1]["interactive"])
            self.assertTrue(failed_prediction[2]["interactive"])
            self.assertEqual(failed_prediction[3:5], (None, ""))
        finally:
            demo.close()

    def test_dark_style_has_responsive_layout_and_keyboard_focus(self):
        self.assertIn("@media (max-width: 700px)", DEMO_CSS)
        self.assertIn("focus-visible", DEMO_CSS)
        self.assertIn("prefers-reduced-motion", DEMO_CSS)
        self.assertIn("linear-gradient", DEMO_CSS)

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Install requirements-demo.txt for Gradio UI test")
    def test_loading_focus_target_keeps_prediction_lock(self):
        """Callback giữ focus ở trạng thái; vẫn khóa cả ba thao tác như P2."""
        demo = build_demo()
        try:
            dependencies = demo.get_config_file()["dependencies"]
            for index in (0, 2):
                script = dependencies[index]["js"]
                self.assertIn("document.getElementById('demo-status')", script)
                self.assertIn("region.tabIndex = 0", script)
                self.assertIn("'role', 'status'", script)
                self.assertIn("'aria-live', 'polite'", script)
                self.assertIn("region.focus({preventScroll: true})", script)
                self.assertEqual(script.count("interactive: false"), 3)
                self.assertNotIn("preventDefault", script)
            self.assertIn("#demo-status:focus-visible", DEMO_CSS)
        finally:
            demo.close()

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Install requirements-demo.txt for Gradio UI test")
    def test_launch_does_not_add_tool_footer_tab_stops(self):
        """Footer công cụ không chen Runs vào luồng Tab của demo local."""
        from overlap_digits.web_demo import main
        with patch("overlap_digits.web_demo.build_demo") as build:
            main([])
        self.assertEqual(build.return_value.launch.call_args.kwargs["footer_links"], [])


if __name__ == "__main__":
    unittest.main()
