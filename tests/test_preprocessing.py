"""Unit tests cho preprocessing ảnh thật của P06.

Các test dùng ảnh tổng hợp nhỏ để kiểm tra xử lý đầu vào, không cần checkpoint
CapsNet hoặc dữ liệu ảnh thật đã thu thập.
"""
import json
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
        """Tạo ảnh xám MOCK có cột nét đen trên nền trắng cho các test đầu vào."""
        self.white_background = np.full((40, 30), 255, dtype=np.uint8)
        self.white_background[8:32, 12:18] = 0

    def test_white_background_is_inverted_and_centered(self):
        """Nền trắng phải đổi sang nền tối và nét sáng được căn giữa canvas."""
        result = preprocess_image(self.white_background)

        self.assertEqual(tuple(result.shape), (1, 36, 36))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())
        self.assertGreater(float(result.max()), 0.9)
        self.assertEqual(float(result[0, 0, 0]), 0.0)

    def test_black_background_with_bright_stroke_is_kept(self):
        """Nền đen sẵn phải giữ polarity, với nét sáng sau crop."""
        image = np.zeros((32, 32), dtype=np.uint8)
        image[10:22, 14:18] = 255

        result = preprocess_image(image)

        self.assertGreater(float(result.max()), 0.9)
        self.assertEqual(float(result[0, 0, 0]), 0.0)

    def test_rgb_image_is_converted_to_grayscale(self):
        """Ảnh RGB được đưa về tensor xám một kênh theo hợp đồng."""
        rgb = np.repeat(self.white_background[..., None], 3, axis=2)
        result = preprocess_image(rgb)

        self.assertEqual(tuple(result.shape), (1, 36, 36))
        self.assertEqual(result.dtype, torch.float32)

    def test_rgba_image_is_supported(self):
        """Ảnh RGBA có alpha được ghép nền và trả tensor hữu hạn."""
        rgba = np.zeros((30, 30, 4), dtype=np.uint8)
        rgba[..., :3] = 0
        rgba[..., 3] = 0
        rgba[8:22, 12:18, :3] = 0
        rgba[8:22, 12:18, 3] = 255

        result = preprocess_image(rgba)

        self.assertEqual(tuple(result.shape), (1, 36, 36))
        self.assertTrue(torch.isfinite(result).all())

    def test_pil_image_is_supported(self):
        """Ảnh Pillow phải được chấp nhận như một đầu vào công khai."""
        result = preprocess_image(Image.fromarray(self.white_background))

        self.assertEqual(tuple(result.shape), (1, 36, 36))

    def test_torch_tensor_is_supported(self):
        """Tensor Torch dense được đổi sang ảnh xám và giữ shape đầu ra chuẩn."""
        tensor = torch.from_numpy(self.white_background.astype(np.float32) / 255.0)
        result = preprocess_image(tensor)

        self.assertEqual(tuple(result.shape), (1, 36, 36))

    def test_image_path_is_supported(self):
        """Ảnh PNG trong thư mục tạm phải đọc được qua đường dẫn."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "handwritten.png"
            Image.fromarray(self.white_background).save(path)
            result = preprocess_image(path)

        self.assertEqual(tuple(result.shape), (1, 36, 36))

    def test_missing_path_raises_file_not_found(self):
        """Đường dẫn không tồn tại phải báo FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            preprocess_image("this-image-does-not-exist.png")

    def test_empty_or_blank_image_is_rejected(self):
        """Ảnh trống hoặc đồng nhất phải bị từ chối vì không có nét."""
        blank = np.zeros((20, 20), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "không tìm thấy nét"):
            preprocess_image(blank)

    def test_non_finite_pixels_are_rejected(self):
        """NaN và vô cực phải bị từ chối trước khi resize."""
        image = np.zeros((20, 20), dtype=np.float32)
        image[5, 5] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN hoặc infinity"):
            preprocess_image(image)

    def test_unsupported_pixel_range_is_rejected(self):
        """Cường độ âm và vượt dải được hỗ trợ phải báo lỗi."""
        image = np.full((20, 20), 300, dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, "pixel phải nằm"):
            preprocess_image(image)

    def test_custom_canvas_and_content_size(self):
        """Kích thước config phi mặc định phải được áp dụng cho vùng nội dung và canvas."""
        config = PreprocessingConfig(canvas_size=40, content_size=30)
        result = preprocess_image(self.white_background, config)

        self.assertEqual(tuple(result.shape), (1, 40, 40))

    def test_invalid_config_is_rejected(self):
        """Các tham số không hợp lệ phải bị phát hiện khi dựng config."""
        with self.assertRaises(ValueError):
            PreprocessingConfig(canvas_size=28, content_size=36)
        with self.assertRaises(ValueError):
            PreprocessingConfig(invert="sometimes")

    def test_config_can_be_serialized_for_checkpoint(self):
        """Config mặc định phải xuất đúng giá trị và khóa JSON đã công bố."""
        config = PreprocessingConfig()
        values = preprocessing_config_dict(config)

        self.assertEqual(values["canvas_size"], 36)
        self.assertEqual(values["content_size"], 28)
        self.assertEqual(values["invert"], "auto")


    def test_ranges_layouts_determinism_and_input_unchanged(self):
        """Đối chiếu dải số, bố trí kênh, tính lặp và dữ liệu gốc qua nhiều dạng đầu vào."""
        image = np.zeros((30, 40), dtype=np.uint8)
        image[8:22, 5:13] = 96
        image[8:22, 25:33] = 220
        before = image.copy()
        expected = preprocess_image(image)
        self.assertTrue(torch.equal(expected, preprocess_image(image)))
        self.assertTrue(torch.isfinite(expected).all())
        self.assertGreater(float(expected.max()), 0.5)
        self.assertGreaterEqual(float(expected.min()), 0)
        self.assertLessEqual(float(expected.max()), 1)
        rgb = np.repeat(image[..., None], 3, axis=-1)
        for variant in (image.astype(np.float64), image.astype(np.float64) / 255,
                        rgb, rgb[..., :1], np.moveaxis(rgb[..., :1], -1, 0),
                        torch.from_numpy(np.moveaxis(rgb, -1, 0))):
            with self.subTest(shape=variant.shape, dtype=variant.dtype):
                self.assertTrue(torch.equal(preprocess_image(variant), expected))
        np.testing.assert_array_equal(image, before)
        # Số nguyên 1 là cường độ 1/255; số thực 1 thuộc dải đã chuẩn hóa.
        dim = (image > 0).astype(np.uint8)
        with self.assertRaisesRegex(ValueError, "quá mờ"):
            preprocess_image(dim)
        self.assertEqual(float(preprocess_image(dim.astype(np.float32)).max()), 1.0)

    def test_alpha_compositing_preserves_gray_and_accepts_path(self):
        """PNG alpha qua Path và mảng phải giữ mức xám khi ghép lên trắng."""
        rgba = np.zeros((28, 28, 4), dtype=np.uint8)
        rgba[7:21, 10:18, 3] = 128
        pil = Image.fromarray(rgba)
        before = pil.tobytes()
        expected = preprocess_image(pil)
        self.assertAlmostEqual(float(expected[0, 18, 18]), 128 / 255, places=6)
        self.assertTrue(torch.equal(preprocess_image(rgba), expected))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "alpha.png"
            pil.save(path)
            self.assertTrue(torch.equal(preprocess_image(str(path)), expected))
        self.assertEqual(pil.tobytes(), before)

    def test_crop_keeps_both_strokes_and_centers_aspect_ratio(self):
        """Hai nét tách nhau phải cùng nằm trong crop, giữ tỷ lệ và padding."""
        image = np.zeros((30, 70), dtype=np.uint8)
        image[12:22, :12] = 160
        image[12:22, 44:56] = 230
        for view in (image, image.T):
            with self.subTest(shape=view.shape):
                pixels = preprocess_image(view)[0].numpy()
                ys, xs = np.where(pixels > 0.15)
                self.assertEqual((ys.min(), ys.max()), (15, 19) if view is image else (4, 31))
                self.assertEqual((xs.min(), xs.max()), (4, 31) if view is image else (15, 19))
                segments = pixels[17, :] if view is image else pixels[:, 17]
                self.assertGreater(float(segments[6]), 0.5)
                self.assertEqual(float(segments[17]), 0.0)
                self.assertGreater(float(segments[29]), 0.7)

    def test_touching_and_overlapping_strokes_on_uneven_background(self):
        """Ảnh tổng hợp chạm và chồng nét phải giữ nội dung hình học chính."""
        for offset in (8, 12):
            with self.subTest(offset=offset):
                image = np.tile(np.linspace(0.10, 0.15, 40), (32, 1))
                image[8:24, 6:18] = 0.32
                region = image[12:25, 6 + offset:18 + offset]
                np.maximum(region, 0.45, out=region)
                pixels = preprocess_image(image, PreprocessingConfig(foreground_threshold=0.2))[0]
                self.assertGreater(float(pixels[:, 6].max()), 0.25)
                self.assertGreater(float(pixels[:, 29].max()), 0.38)
                self.assertEqual(float(pixels[:, 0].max()), 0.0)

    def test_invalid_input_shape_dtype_and_pixels(self):
        """Xác minh ngoại lệ cho layout, kiểu dữ liệu hoặc cường độ pixel không hợp lệ."""
        for image in (np.empty((0, 10)), np.zeros((3, 12, 4)), np.zeros((2, 8, 2)),
                      np.full((8, 8), -1), np.full((8, 8), 255.000001),
                      np.full((8, 8), np.inf)):
            with self.subTest(shape=image.shape, dtype=image.dtype), self.assertRaises(ValueError):
                preprocess_image(image)
        for image in (12, [[0, 1]], np.zeros((8, 8), dtype=complex), np.zeros((8, 8), dtype=bool)):
            with self.subTest(type=type(image)), self.assertRaises(TypeError):
                preprocess_image(image)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.png"
            path.write_bytes(b"MOCK corrupt")
            with self.assertRaises(OSError):
                preprocess_image(path)

    def test_uniform_images_rejected_in_every_polarity(self):
        """Ảnh đồng nhất phải bị từ chối cả khi ép đảo hoặc ép giữ màu."""
        for level in (0, 127, 255):
            for mode in ("auto", "always", "never"):
                with self.subTest(level=level, mode=mode), self.assertRaises(ValueError):
                    preprocess_image(np.full((12, 12), level, dtype=np.uint8),
                                     PreprocessingConfig(invert=mode))

    def test_config_json_round_trip(self):
        """Config xuất JSON và dựng lại phải bằng nhau và cho tensor giống nhau."""
        config = PreprocessingConfig(content_size=24, invert="always", foreground_threshold=0.15)
        restored = PreprocessingConfig(**json.loads(json.dumps(config.to_dict())))
        self.assertEqual(restored, config)
        self.assertTrue(torch.equal(preprocess_image(self.white_background, restored),
                                    preprocess_image(self.white_background, config)))
        for threshold in (True, "0.08", float("inf"), float("nan")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                PreprocessingConfig(foreground_threshold=threshold)


class BackgroundCorrectionTests(unittest.TestCase):
    """Regression MOCK cho P06-BG-01 với vị trí nét và nền biết trước."""

    @staticmethod
    def make_fixture(background, first_strength=0.28, second_strength=0.12,
                     *, dark_strokes=True, connected=False, repeated=False, edge=False):
        """Tạo ảnh 72×72 và mask hai nét để biết chính xác nền và chữ.

        background là mức xám vô hướng hoặc mảng, strength là độ chênh
        cường độ. Các cờ chọn nét tối/sáng, nét nối nhau, hình lặp hoặc sát
        mép. Trả ảnh float32 và hai mặt nạ nét độc lập.
        """
        image = np.broadcast_to(background, (72, 72)).astype(np.float32).copy()
        first = np.zeros(image.shape, dtype=bool)
        second = np.zeros_like(first)
        left = 0 if edge else 17
        first[22:50, left:left + 4] = True
        second[22:50, 51:55] = True
        if not repeated:
            second[46:50, 43:55] = True
        if connected:
            first[35:39, left + 4:51] = True
        direction = -1.0 if dark_strokes else 1.0
        image[first] += direction * first_strength
        image[second] += direction * second_strength
        return image, first, second

    def test_p06_bg_01_gray_paper_and_faint_second_digit(self):
        """Tái hiện nền xám legacy, kiểm tra cả hai nét ở chế độ sửa nền."""
        image, _, _ = self.make_fixture(0.43)
        legacy = preprocess_image(image)
        self.assertGreater(float(legacy[0, 18, 18]), 0.3)
        for method in ("global", "adaptive"):
            with self.subTest(method=method):
                result = preprocess_image(image, PreprocessingConfig(background_method=method))
                self.assertLess(float(result[0, 18, 18]), 0.03)
                # Sau khi căn giữa, hai nét phải nằm ở hai nửa và có mức xám khác nhau.
                strong = float(result[0, :, :15].max())
                weak = float(result[0, :, 21:].max())
                self.assertGreater(strong, 0.8)
                self.assertGreater(weak, 0.20)
                self.assertLess(weak, strong - 0.20)

    def test_p06_bg_01_adaptive_foreground_preservation(self):
        """Đối chiếu trực tiếp mặt nạ độc lập qua nhiều kiểu nền và hai chữ."""
        from overlap_digits.preprocessing import _remove_background

        x = np.linspace(0, 1, 72, dtype=np.float32)
        gradient = 0.56 + 0.30 * x
        shadow = np.where(x < 0.45, 0.56, 0.83)
        for background, dark_strokes, connected, repeated, edge in (
            (1.0, True, False, False, False),
            (0.43, True, False, True, False),
            (0.0, False, False, False, False),
            (gradient, True, False, False, False),
            (shadow, True, False, True, False),
            (gradient, True, True, False, False),
            (0.8, True, False, True, True),
        ):
            with self.subTest(dark=dark_strokes, connected=connected, repeated=repeated, edge=edge):
                image, first, second = self.make_fixture(
                    background, dark_strokes=dark_strokes, connected=connected,
                    repeated=repeated, edge=edge,
                )
                config = PreprocessingConfig(background_method="adaptive",
                                             invert="always" if connected else "auto")
                corrected = _remove_background(image, config)
                # 95% là ngưỡng độc lập để cho phép vài pixel ở nơi giao bóng và nét.
                self.assertGreaterEqual(float(np.mean(corrected[first] > 0.2)), 0.95)
                self.assertGreaterEqual(float(np.mean(corrected[second] > 0.15)), 0.95)
                self.assertLessEqual(float(np.mean(corrected[~(first | second)] > 0.08)), 0.01)
                result = preprocess_image(image, config)
                self.assertEqual((result.shape, result.dtype), (torch.Size([1, 36, 36]), torch.float32))
                self.assertTrue(bool(torch.isfinite(result).all()))
                self.assertGreaterEqual(float(result.min()), 0.0)
                self.assertLessEqual(float(result.max()), 1.0)
                self.assertFalse(bool(result[:, :4, :].any()))
                self.assertFalse(bool(result[:, :, :4].any()))
                self.assertTrue(torch.equal(result, preprocess_image(image.copy(), config)))

    def test_p06_bg_01_rejects_uniform_and_subthreshold_inputs(self):
        """Ảnh trống hoặc chỉ chênh 0,005 không được tạo thành nét giả."""
        for method in ("global", "adaptive"):
            config = PreprocessingConfig(background_method=method)
            for level in (0.0, 0.43, 1.0):
                with self.assertRaisesRegex(ValueError, "không tìm thấy nét"):
                    preprocess_image(np.full((72, 72), level, dtype=np.float32), config)
            faint, _, _ = self.make_fixture(0.6, 0.005, 0.005)
            with self.assertRaisesRegex(ValueError, "tương phản"):
                preprocess_image(faint, config)

    def test_p06_bg_01_single_digit_and_rgba(self):
        """Một nét trên RGBA trong suốt phải trùng kết quả ảnh xám nền trắng."""
        rgba = np.zeros((72, 72, 4), dtype=np.uint8)
        rgba[22:50, 17:22, 3] = 255
        original = rgba.copy()
        gray = np.ones((72, 72), dtype=np.float32)
        gray[22:50, 17:22] = 0
        config = PreprocessingConfig(background_method="adaptive")
        expected = preprocess_image(gray, config)
        for image in (rgba, Image.fromarray(rgba), torch.from_numpy(rgba)):
            self.assertTrue(torch.equal(preprocess_image(image, config), expected))
        np.testing.assert_array_equal(rgba, original)
        rows, columns = torch.where(expected[0] > 0.1)
        self.assertEqual(int(rows.max() - rows.min() + 1), 28)
        self.assertEqual(int(columns.max() - columns.min() + 1), 5)

    def test_p06_bg_01_preserves_validation(self):
        """Chế độ adaptive vẫn báo lỗi ảnh hỏng hoặc dữ liệu NaN, Inf."""
        config = PreprocessingConfig(background_method="adaptive")
        for value in (np.nan, np.inf):
            image = np.full((9, 9), value)
            with self.assertRaisesRegex(ValueError, "NaN"):
                preprocess_image(image, config)
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / "bad.png"
            broken.write_bytes(b"not an image")
            with self.assertRaises(OSError):
                preprocess_image(broken, config)

    def test_p06_bg_01_config_version_and_json(self):
        """Payload cũ giữ nguyên, payload mới chứa thuật toán và sàn nhiễu."""
        legacy = dict(canvas_size=36, content_size=28, foreground_threshold=0.08, invert="auto")
        self.assertEqual(preprocessing_config_dict(PreprocessingConfig(**legacy)), legacy)
        config = PreprocessingConfig(background_method="adaptive", background_noise_floor=0.04)
        payload = json.loads(json.dumps(preprocessing_config_dict(config)))
        self.assertEqual(payload["background_method"], "adaptive")
        self.assertEqual(payload["background_noise_floor"], 0.04)
        self.assertEqual(PreprocessingConfig(**payload), config)
        for fields in ({"background_method": "bad"}, {"background_noise_floor": False},
                       {"background_noise_floor": 0.04},
                       {"background_method": "adaptive", "background_noise_floor": np.nan}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                PreprocessingConfig(**fields)


class ScanStyleTests(unittest.TestCase):
    """Dùng mask MOCK độc lập để kiểm tra ảnh scan và tensor riêng biệt."""

    config = PreprocessingConfig(background_method="scan-v1")

    def test_scan_style_polarity_shadow_and_two_strokes(self):
        """Nền trắng, xám, đen, gradient và bóng đều giữ hai nét mạnh/yếu."""
        from overlap_digits.preprocessing import enhance_document_image, preprocess_scanned_image

        x = np.linspace(0, 1, 72, dtype=np.float32)
        cases = ((1.0, True, False, False), (0.43, True, False, True),
                 (0.0, False, False, False), (0.56 + 0.30 * x, True, True, False),
                 (np.where(x < 0.45, 0.56, 0.83), True, False, True))
        for index, (background, dark, connected, repeated) in enumerate(cases):
            with self.subTest(case=index):
                image, one, two = BackgroundCorrectionTests.make_fixture(
                    background, dark_strokes=dark, connected=connected, repeated=repeated,
                )
                saved = image.copy()
                scan = enhance_document_image(image, self.config)
                self.assertEqual(scan.shape, image.shape)
                self.assertEqual(scan.dtype, np.float32)
                self.assertGreaterEqual(float(np.mean(scan[~(one | two)] >= 0.92)), 0.99)
                self.assertGreaterEqual(float(np.mean(scan[one] < 0.8)), 0.95)
                self.assertGreaterEqual(float(np.mean(scan[two] < 0.85)), 0.95)
                tensor = preprocess_scanned_image(scan, self.config)
                self.assertTrue(torch.equal(tensor, preprocess_image(image, self.config)))
                self.assertEqual((tuple(tensor.shape), tensor.dtype), ((1, 36, 36), torch.float32))
                self.assertTrue(bool(torch.isfinite(tensor).all()))
                self.assertGreaterEqual(float(tensor.min()), 0.0)
                self.assertLessEqual(float(tensor.max()), 1.0)
                self.assertFalse(bool(tensor[:, :4, :].any()))
                self.assertGreater(float(tensor[0, :, :16].max()), 0.25)
                self.assertGreater(float(tensor[0, :, 20:].max()), 0.15)
                np.testing.assert_array_equal(image, saved)

    def test_scan_style_discards_frame_but_retains_edge_digit(self):
        """Bỏ đường viền rời và nhiễu góc, giữ nét chữ thật chạm cạnh."""
        from overlap_digits.preprocessing import enhance_document_image

        clean, first, second = BackgroundCorrectionTests.make_fixture(0.8, edge=True)
        dirty = clean.copy()
        dirty[1, 16:65] = 0.3
        for j in range(4):
            dirty[j, j] = 0.3
        scan = enhance_document_image(dirty, self.config)
        self.assertGreater(float(scan[1, 32]), 0.95)
        self.assertGreater(float(scan[2, 2]), 0.95)
        self.assertGreaterEqual(float(np.mean(scan[first] < 0.8)), 0.95)
        self.assertGreaterEqual(float(np.mean(scan[second] < 0.85)), 0.95)
        self.assertTrue(torch.equal(preprocess_image(dirty, self.config),
                                    preprocess_image(clean, self.config)))

    def test_scan_style_single_thin_rgba_and_resolution(self):
        """Nét RGBA mảnh giữ polarity và tỷ lệ từ ảnh nguồn tới tensor."""
        from overlap_digits.preprocessing import enhance_document_image

        image = np.zeros((72, 72, 4), dtype=np.uint8)
        image[18:54, 32:34, 3] = 255
        scan = enhance_document_image(Image.fromarray(image), self.config)
        self.assertEqual(float(scan[0, 0]), 1.0)
        self.assertLess(float(scan[35, 32]), 0.1)
        result = preprocess_image(image, self.config)
        rows, columns = torch.where(result[0] > 0.1)
        self.assertEqual(int(rows.max() - rows.min() + 1), 28)
        self.assertEqual(int(columns.max() - columns.min() + 1), 2)
        large = Image.fromarray(image).resize((1024, 768), Image.Resampling.NEAREST)
        self.assertEqual(enhance_document_image(large, self.config).shape, (384, 512))

    def test_scan_style_validation_and_version(self):
        """Từ chối ảnh trống/NaN, config sai và kiểm tra JSON ghi phiên bản."""
        from overlap_digits.preprocessing import enhance_document_image, preprocess_scanned_image

        for level in (0, 0.45, 1, np.nan):
            with self.subTest(level=level), self.assertRaises(ValueError):
                enhance_document_image(np.full((72, 72), level), self.config)
        with self.assertRaisesRegex(ValueError, "scan-v1"):
            enhance_document_image(np.zeros((9, 9)), PreprocessingConfig())
        with self.assertRaises(ValueError):
            preprocess_scanned_image(np.zeros((3, 9, 9)), self.config)
        encoded = json.loads(json.dumps(self.config.to_dict()))
        self.assertEqual(encoded["background_method"], "scan-v1")
        self.assertEqual(PreprocessingConfig(**encoded), self.config)


if __name__ == "__main__":
    unittest.main()
