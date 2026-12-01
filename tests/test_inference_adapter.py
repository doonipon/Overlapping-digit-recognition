"""Kiểm adapter P06-C với fixture; không phải evidence accuracy ảnh thật."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch import nn
from overlap_digits.inference import InferenceSession, predict_request
from overlap_digits.labels import encode_labels


class AdapterModel(nn.Module):
    """Model fixture chọn cặp lặp [6,6], không phải checkpoint đã train."""

    def forward(self, image):
        """Trả vector capsule có đầu ra kiểm soát."""
        caps = torch.zeros(1, 65, 16)
        caps[0, encode_labels([6, 6]), 0] = 0.9
        return caps


class RequestAdapterTests(unittest.TestCase):
    """Các lỗi/blocked đều phải xóa prediction của request hiện tại."""

    def setUp(self):
        """Tạo fixture CPU với mức xám thay đổi."""
        self.session = InferenceSession(AdapterModel())
        self.image = torch.linspace(0, 1, 1296).reshape(1, 1, 36, 36)

    def test_tensor_success_preserves_repeated_labels(self):
        """Giữ [6,6] và schema ổn định, không có confidence."""
        result = predict_request(self.session, self.image, input_mode="tensor")
        self.assertEqual(set(result), {"status", "prediction", "error"})
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["error"])
        self.assertEqual(result["prediction"]["labels"], [6, 6])
        self.assertNotIn("confidence", result["prediction"])

    def test_success_then_error_clears_prediction(self):
        """Ảnh trống sau thành công không giữ prediction cũ."""
        first = predict_request(self.session, self.image, input_mode="tensor")
        failed = predict_request(self.session, torch.zeros(1, 1, 36, 36), input_mode="tensor")
        self.assertEqual(first["status"], "ok")
        self.assertEqual(failed["status"], "error")
        self.assertIsNone(failed["prediction"])

    def test_real_image_blocked_before_forward(self):
        """Raw path/PIL/NumPy/Tensor bị chặn trước model và đọc file."""
        for image in ("missing.png", Path("missing.png"), Image.new("RGB", (40, 50)),
                      np.zeros((40, 50)), torch.zeros(40, 50), None):
            with self.subTest(kind=type(image)):
                with patch.object(self.session.model, "forward", side_effect=AssertionError("no forward")):
                    result = predict_request(self.session, image, input_mode="real-image")
                self.assertEqual(result["status"], "blocked")
                self.assertIsNone(result["prediction"])
                self.assertEqual(result["error"]["code"], "preprocessing_compatibility")

    def test_blocked_without_session(self):
        """UI nhận blocker trước khi nạp checkpoint."""
        self.assertEqual(predict_request(None, None, input_mode="real-image")["status"], "blocked")

    def test_missing_session(self):
        """Session chưa nạp không tạo prediction giả."""
        result = predict_request(None, self.image, input_mode="tensor")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["prediction"])

    def test_unknown_mode(self):
        """Trả mã lỗi rõ cho mode không được hỗ trợ."""
        result = predict_request(self.session, self.image, input_mode="unknown")
        self.assertEqual(result["error"]["code"], "invalid_input_mode")
        self.assertIsNone(result["prediction"])

    def test_p04_png_path(self):
        """PNG chuẩn P04 đi qua cùng session API."""
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "fixture.png"
            Image.fromarray(np.arange(1296, dtype=np.uint16).reshape(36, 36).astype(np.uint8)).save(p)
            result = predict_request(self.session, p, input_mode="p04-png")
        self.assertEqual(result["status"], "ok")

    def test_no_silent_raw_array_as_png(self):
        """Không tự coi raw array là PNG đã chuẩn hóa."""
        result = predict_request(self.session, np.zeros((36, 36)), input_mode="p04-png")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["prediction"])

    def test_runtime_failure_clears_prediction(self):
        """Lỗi model trả envelope không có prediction."""
        with patch.object(self.session.model, "forward", side_effect=RuntimeError("fixture failure")):
            result = predict_request(self.session, self.image, input_mode="tensor")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["prediction"])
        self.assertIn("fixture failure", result["error"]["message"])


if __name__ == "__main__":
    unittest.main()
