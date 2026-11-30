"""P06-C: ảnh và predictions đều là fixture MOCK, không đo accuracy thật."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image

from overlap_digits.web_demo import DemoController, MockAdapter, build_demo, MAX_UPLOAD_BYTES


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
            self.assertEqual(len(config["dependencies"]), 3)
            self.assertEqual(len(config["dependencies"][0]["outputs"]), 3)
            self.assertEqual(len(config["dependencies"][1]["outputs"]), 3)
            self.assertEqual(len(config["dependencies"][2]["outputs"]), 4)
        finally:
            demo.close()


if __name__ == "__main__":
    unittest.main()
