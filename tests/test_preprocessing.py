"""Unit tests cho preprocessing ảnh thật của P06.

Các test dùng ảnh tổng hợp nhỏ để kiểm tra xử lý đầu vào, không cần checkpoint
CapsNet hoặc dữ liệu ảnh thật đã thu thập.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from overlap_digits.preprocessing import (
    PreprocessingConfig,
    preprocess_image,
    preprocessing_config_dict,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        # Tạo một chữ số giả lập: nền trắng, nét đen ở giữa ảnh.
        self.white_background = np.full((40, 30), 255, dtype=np.uint8)
        self.white_background[8:32, 12:18] = 0

    def test_white_background_is_inverted_and_centered(self):
        result = preprocess_image(self.white_background)

        self.assertEqual(tuple(result.shape), (1, 36, 36))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())
        self.assertGreater(float(result.max()), 0.9)
        self.assertEqual(float(result[0, 0, 0]), 0.0)

    def test_black_background_with_bright_stroke_is_kept(self):
        image = np.zeros((32, 32), dtype=np.uint8)
        image[10:22, 14:18] = 255

        result = preprocess_image(image)

        self.assertGreater(float(result.max()), 0.9)
        self.assertEqual(float(result[0, 0, 0]), 0.0)

    def test_rgb_image_is_converted_to_grayscale(self):
        rgb = np.repeat(self.white_background[..., None], 3, axis=2)
        result = preprocess_image(rgb)

        self.assertEqual(tuple(result.shape), (1, 36, 36))
        self.assertEqual(result.dtype, torch.float32)

    def test_rgba_image_is_supported(self):
        rgba = np.zeros((30, 30, 4), dtype=np.uint8)
        rgba[..., :3] = 0
        rgba[..., 3] = 0
        rgba[8:22, 12:18, :3] = 0
        rgba[8:22, 12:18, 3] = 255

        result = preprocess_image(rgba)

        self.assertEqual(tuple(result.shape), (1, 36, 36))
        self.assertTrue(torch.isfinite(result).all())

    def test_pil_image_is_supported(self):
        result = preprocess_image(Image.fromarray(self.white_background))

        self.assertEqual(tuple(result.shape), (1, 36, 36))

    def test_torch_tensor_is_supported(self):
        tensor = torch.from_numpy(self.white_background.astype(np.float32) / 255.0)
        result = preprocess_image(tensor)

        self.assertEqual(tuple(result.shape), (1, 36, 36))

    def test_image_path_is_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "handwritten.png"
            Image.fromarray(self.white_background).save(path)
            result = preprocess_image(path)

        self.assertEqual(tuple(result.shape), (1, 36, 36))

    def test_missing_path_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            preprocess_image("this-image-does-not-exist.png")

    def test_empty_or_blank_image_is_rejected(self):
        blank = np.zeros((20, 20), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "không tìm thấy nét"):
            preprocess_image(blank)

    def test_non_finite_pixels_are_rejected(self):
        image = np.zeros((20, 20), dtype=np.float32)
        image[5, 5] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN hoặc infinity"):
            preprocess_image(image)

    def test_unsupported_pixel_range_is_rejected(self):
        image = np.full((20, 20), 300, dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, "pixel phải nằm"):
            preprocess_image(image)

    def test_custom_canvas_and_content_size(self):
        config = PreprocessingConfig(canvas_size=40, content_size=30)
        result = preprocess_image(self.white_background, config)

        self.assertEqual(tuple(result.shape), (1, 40, 40))

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            PreprocessingConfig(canvas_size=28, content_size=36)
        with self.assertRaises(ValueError):
            PreprocessingConfig(invert="sometimes")

    def test_config_can_be_serialized_for_checkpoint(self):
        config = PreprocessingConfig()
        values = preprocessing_config_dict(config)

        self.assertEqual(values["canvas_size"], 36)
        self.assertEqual(values["content_size"], 28)
        self.assertEqual(values["invert"], "auto")


if __name__ == "__main__":
    unittest.main()
