"""Kiểm thử P06-B bằng tensor/ảnh/checkpoint fixture, không đo accuracy ảnh thật."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from overlap_digits.inference import (
    InferenceError, InferenceSession, MAPPING_VERSION, P04_PREPROCESSING, read_p04_png,
)
from overlap_digits.labels import encode_labels
from overlap_digits.models import CapsNet
from overlap_digits.predict import main
from overlap_digits.training.checkpoint import create_checkpoint


def input_tensor():
    """Tạo ảnh tensor phi đồng màu làm fixture, không phải ảnh thật."""
    return torch.linspace(0, 1, 36 * 36).reshape(1, 1, 36, 36)


class FixtureCapsules(nn.Module):
    """Model nhỏ có đầu ra kiểm soát để kiểm tra decode và trạng thái inference."""

    def __init__(self, class_id=3):
        """Khởi tạo đúng một capsule lớn nhất và buffer để kiểm tra bất biến."""
        super().__init__()
        self.values = nn.Parameter(torch.zeros(65, 16))
        with torch.no_grad():
            self.values[class_id, 0] = 0.8
        self.register_buffer("marker", torch.tensor(1.0))
        self.observed = None

    def forward(self, image):
        """Ghi lại eval/no_grad/inference_mode và trả vector capsule fixture."""
        self.observed = (self.training, torch.is_grad_enabled(),
                         torch.is_inference_mode_enabled(), image.device.type)
        return self.values.unsqueeze(0)


def checkpoint_fixture(model):
    """Tạo checkpoint cấu trúc thật nhưng trọng số fixture chưa huấn luyện."""
    optimizer = torch.optim.Adam(model.parameters())
    return create_checkpoint(
        model=model, optimizer=optimizer, epoch=0, seed=42,
        best_val_all_label_accuracy=0.0, run_id="p06b-untrained-fixture",
        code_commit="a" * 40, config={"fixture": True},
        preprocessing=dict(P04_PREPROCESSING), input_size=[1, 36, 36],
        dataset_version="fixture", manifest_hash="b" * 64,
        class_mapping_version=MAPPING_VERSION,
    )


class TensorInferenceTests(unittest.TestCase):
    """Kiểm tra hợp đồng và giải mã từ model giả đã đánh dấu."""

    def test_single_different_and_repeated_labels(self):
        """Phân biệt đơn/cặp lặp và giữ cặp khác theo mapping chính thức."""
        for labels in ([3], [3, 8], [3, 3]):
            with self.subTest(labels=labels):
                class_id = encode_labels(labels)
                result = InferenceSession(FixtureCapsules(class_id)).predict_tensor(input_tensor())
                self.assertEqual(result["class_id"], class_id)
                self.assertEqual(result["labels"], labels)
                self.assertEqual(len(result["scores"]), 65)
                self.assertAlmostEqual(result["capsule_score"], 0.8)
        self.assertEqual(encode_labels([8, 3]), encode_labels([3, 8]))

    def test_cpu_eval_inference_mode_and_no_mutation(self):
        """Không tạo gradient hoặc thay tensor/state, dù model được bật train lại."""
        model = FixtureCapsules().train()
        session = InferenceSession(model)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        image = input_tensor().requires_grad_()
        original = image.detach().clone()
        model.train()
        first = session.predict_tensor(image)
        second = session.predict_tensor(image)
        self.assertEqual(first, second)
        self.assertEqual(model.observed, (False, False, True, "cpu"))
        self.assertIsNone(image.grad)
        self.assertTrue(torch.equal(image.detach(), original))
        for k, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[k]))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_invalid_input_tensor(self):
        """Từ chối shape/type/dtype/device/range/nonfinite và ảnh đồng màu."""
        bad = [None, input_tensor().numpy(), torch.zeros(0, 1, 36, 36),
               torch.zeros(1, 36, 36), torch.zeros(2, 1, 36, 36),
               input_tensor().double(), input_tensor().long(),
               torch.zeros(1, 1, 36, 36), torch.ones(1, 1, 36, 36),
               input_tensor() - 0.1, input_tensor() + 0.1,
               torch.full((1, 1, 36, 36), float("nan")),
               torch.full((1, 1, 36, 36), float("inf")),
               torch.empty(1, 1, 36, 36, device="meta")]
        session = InferenceSession(FixtureCapsules())
        for image in bad:
            with self.subTest(kind=str(type(image)), shape=getattr(image, "shape", None)):
                with self.assertRaises(InferenceError):
                    session.predict_tensor(image)

    def test_invalid_model_output(self):
        """Không xuất kết quả cho model sai shape/dtype hoặc có NaN/Inf."""
        model = FixtureCapsules()
        session = InferenceSession(model)
        for output in (None, torch.zeros(1, 64, 16), torch.zeros(1, 65, 16).double(),
                       torch.full((1, 65, 16), float("nan")),
                       torch.full((1, 65, 16), float("inf"))):
            with self.subTest(output_type=type(output)):
                with patch.object(model, "forward", return_value=output):
                    with self.assertRaises(InferenceError):
                        session.predict_tensor(input_tensor())

    def test_argmax_uses_length_not_largest_coordinate(self):
        """Chọn chuẩn L2 lớn hơn thay vì phần tử lớn nhất của vector."""
        model = FixtureCapsules()
        with torch.no_grad():
            model.values.zero_()
            model.values[3, 0] = 0.8
            model.values[37, :4] = 0.5
        result = InferenceSession(model).predict_tensor(input_tensor())
        self.assertEqual(result["labels"], [3, 3])

    def test_argmax_tie_is_deterministic(self):
        """Khi hai độ dài bằng nhau, torch.argmax chọn ID nhỏ hơn."""
        model = FixtureCapsules(4)
        with torch.no_grad():
            model.values[3] = model.values[4]
        self.assertEqual(InferenceSession(model).predict_tensor(input_tensor())["class_id"], 3)


class PngInputTests(unittest.TestCase):
    """Kiểm tra PNG đã chuẩn hóa, không thử lại preprocessing P06-A."""

    def setUp(self):
        """Tạo thư mục fixture độc lập và ảnh có mức xám liên tục."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pixels = np.arange(36 * 36, dtype=np.uint16).reshape(36, 36).astype(np.uint8)
        self.path = self.root / "prepared.png"
        Image.fromarray(self.pixels).save(self.path)

    def test_exact_p04_pixel_scale(self):
        """Đọc nguyên pixel uint8/255, không crop/resize/đảo màu."""
        image = read_p04_png(self.path)
        self.assertEqual(image.shape, (1, 1, 36, 36))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(image.device.type, "cpu")
        np.testing.assert_array_equal(image.numpy()[0, 0], self.pixels.astype(np.float32) / 255)

    def test_invalid_image_files(self):
        """Từ chối ảnh thiếu/hỏng/rỗng, JPEG, RGB, sai size và ảnh trơn."""
        empty = self.root / "empty.png"
        empty.write_bytes(b"")
        corrupt = self.root / "corrupt.png"
        corrupt.write_bytes(b"not an image")
        paths = [self.root / "missing.png", self.root, empty, corrupt]
        for name, image in [
            ("rgb.png", Image.new("RGB", (36, 36))),
            ("size.png", Image.new("L", (35, 36))),
            ("black.png", Image.new("L", (36, 36), 0)),
            ("white.png", Image.new("L", (36, 36), 255)),
            ("image.jpg", Image.fromarray(self.pixels)),
        ]:
            path = self.root / name
            image.save(path)
            paths.append(path)
        for path in paths:
            with self.subTest(path=path.name):
                with self.assertRaises(InferenceError):
                    read_p04_png(path)

    def test_predict_png_reuses_tensor_api(self):
        """Hai đường gọi ảnh/tensor trả cùng kết quả."""
        session = InferenceSession(FixtureCapsules(37))
        self.assertEqual(session.predict_png(self.path), session.predict_tensor(read_p04_png(self.path)))

    def test_cli_success_and_user_errors(self):
        """CLI xuất JSON hoặc lỗi rõ ràng với mã 2, không để lại prediction cũ."""
        fake = InferenceSession(FixtureCapsules(37))
        with patch.object(InferenceSession, "from_checkpoint", return_value=fake):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["--image", str(self.path), "--checkpoint", "fixture.pt",
                             "--input-mode", "p04-png"])
            self.assertEqual(code, 0)
            result = json.loads(out.getvalue())
            self.assertEqual(result["labels"], [3, 3])
            self.assertNotIn("confidence", result)
            self.assertEqual(err.getvalue(), "")
        for mode, image in [("real-image", self.path), ("p04-png", self.root / "missing.png")]:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["--image", str(image), "--checkpoint", "missing.pt",
                             "--input-mode", mode])
            self.assertEqual(code, 2)
            self.assertEqual(out.getvalue(), "")
            self.assertNotIn("Traceback", err.getvalue())
            self.assertIn("Lỗi P06-B", err.getvalue())

    def test_cli_checkpoint_error(self):
        """Ảnh hợp lệ với checkpoint thiếu phải trả lỗi thân thiện."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--image", str(self.path), "--checkpoint", str(self.root / "missing.pt"),
                         "--input-mode", "p04-png"])
        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("checkpoint", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())


class CheckpointInferenceTests(unittest.TestCase):
    """Nạp checkpoint fixture từ disk, tái dùng loader P04 và strict state_dict."""

    def setUp(self):
        """Tạo checkpoint model nhỏ để kiểm tra metadata mà không train."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "fixture.pt"
        self.checkpoint = checkpoint_fixture(FixtureCapsules(37))
        torch.save(self.checkpoint, self.path)

    def test_loader_weights_only_metadata_and_strict(self):
        """Xác minh loader hiện có dùng CPU/weights_only rồi nạp đúng model."""
        original_load = torch.load
        with patch("overlap_digits.inference.CapsNet", FixtureCapsules):
            with patch("overlap_digits.training.checkpoint.torch.load", wraps=original_load) as load:
                session = InferenceSession.from_checkpoint(self.path)
        self.assertTrue(load.call_args.kwargs["weights_only"])
        self.assertEqual(load.call_args.kwargs["map_location"], "cpu")
        self.assertEqual(session.predict_tensor(input_tensor())["labels"], [3, 3])
        self.assertEqual(session.run_id, "p06b-untrained-fixture")

    def test_reject_incompatible_metadata_without_rewriting(self):
        """Sai version/mapping/size/preprocessing hoặc thiếu trường đều bị chặn."""
        for field, value in [("checkpoint_version", "2"), ("class_mapping_version", "f" * 40),
                             ("input_size", [1, 28, 28]),
                             ("preprocessing", {"invert": "auto"}),
                             ("manifest_hash", "bad"), ("model_state", {})]:
            candidate = copy.deepcopy(self.checkpoint)
            candidate[field] = value
            torch.save(candidate, self.path)
            before = self.path.read_bytes()
            with self.subTest(field=field), patch("overlap_digits.inference.CapsNet", FixtureCapsules):
                with self.assertRaises(InferenceError):
                    InferenceSession.from_checkpoint(self.path)
            self.assertEqual(self.path.read_bytes(), before)
        candidate = copy.deepcopy(self.checkpoint)
        del candidate["preprocessing"]
        torch.save(candidate, self.path)
        with patch("overlap_digits.inference.CapsNet", FixtureCapsules):
            with self.assertRaises(InferenceError):
                InferenceSession.from_checkpoint(self.path)

    def test_config_exact_match_or_error(self):
        """Config là đối chiếu metadata, không dùng để thay preprocessing."""
        config = self.root / "config.json"
        with patch("overlap_digits.inference.CapsNet", FixtureCapsules):
            config.write_text(json.dumps(self.checkpoint["config"]), encoding="utf-8")
            InferenceSession.from_checkpoint(self.path, config_path=config)
            for text in ('{"fixture": false}', "[]", "{broken"):
                config.write_text(text, encoding="utf-8")
                with self.assertRaises(InferenceError):
                    InferenceSession.from_checkpoint(self.path, config_path=config)

    def test_invalid_checkpoint_file(self):
        """File thiếu/rỗng/hỏng không được coi là checkpoint hợp lệ."""
        for content in (b"", b"not a checkpoint"):
            self.path.write_bytes(content)
            with self.assertRaises(InferenceError):
                InferenceSession.from_checkpoint(self.path)
        with self.assertRaises(InferenceError):
            InferenceSession.from_checkpoint(self.root / "missing.pt")

    def test_real_capsnet_architecture_untrained_fixture(self):
        """Tích hợp kiến trúc CapsNet thật với checkpoint chưa train, không đo accuracy."""
        torch.manual_seed(42)
        model = CapsNet()
        torch.save(checkpoint_fixture(model), self.path)
        with torch.inference_mode():
            expected = model.eval()(input_tensor())
        session = InferenceSession.from_checkpoint(self.path)
        actual = session.predict_tensor(input_tensor())
        self.assertEqual(actual["class_id"], int(expected.norm(dim=-1).argmax()))
        self.assertEqual(len(actual["scores"]), 65)
        self.assertTrue(all(p.device.type == "cpu" for p in session.model.parameters()))


class TrainedCheckpointIntegrationTests(unittest.TestCase):
    """Chỉ chạy binary checkpoint được người dùng cung cấp, không dùng mock thay thế."""

    @unittest.skipUnless(os.environ.get("P06B_CHECKPOINT"),
                         "Chưa chỉ định checkpoint đã train: đặt P06B_CHECKPOINT ngoài Git.")
    def test_supplied_trained_checkpoint_cpu(self):
        """Nạp checkpoint đã train thật; ảnh PNG tùy chọn hoặc tensor fixture ghi rõ."""
        path = Path(os.environ["P06B_CHECKPOINT"])
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.assertGreater(payload["epoch"], 0)
        session = InferenceSession.from_checkpoint(path)
        image_path = os.environ.get("P06B_IMAGE")
        image = read_p04_png(image_path) if image_path else input_tensor()
        result = session.predict_tensor(image)
        self.assertIn(result["class_id"], range(65))
        self.assertIn(len(result["labels"]), (1, 2))
        self.assertEqual(result["run_id"], payload["run_id"])


if __name__ == "__main__":
    unittest.main()
