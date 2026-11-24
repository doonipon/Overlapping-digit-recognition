"""Kiểm thử Margin Loss bằng scores trực tiếp, không cần model hoặc MNIST."""

import importlib
import json
from pathlib import Path
import unittest

import torch

from overlap_digits.labels import CLASS_COUNT, encode_labels
from overlap_digits.losses import MarginLoss


class MarginLossTests(unittest.TestCase):
    def setUp(self):
        self.loss = MarginLoss()

    def test_manual_formula_and_mapping(self):
        """Nhãn đơn/đôi/lặp dùng cùng một class ID, đối chiếu tính tay từng lớp."""
        labels = [[3], [3, 3], [3, 8], [8, 3]]
        ids = torch.tensor([encode_labels(row) for row in labels])
        self.assertNotEqual(ids[0].item(), ids[1].item())
        self.assertEqual(ids[2].item(), ids[3].item())
        scores = torch.linspace(0, 1, 4 * CLASS_COUNT, dtype=torch.float64).reshape(4, CLASS_COUNT)
        expected = []
        for row, target in zip(scores.tolist(), ids.tolist()):
            total = 0.
            for class_id, score in enumerate(row):
                total += max(0., .9 - score) ** 2 if class_id == target else .5 * max(0., score - .1) ** 2
            expected.append(total)
        actual = self.loss(scores, ids)
        self.assertEqual(actual.ndim, 0)
        self.assertAlmostEqual(actual.item(), sum(expected) / len(expected), places=12)

    def test_reduction_sum_classes_mean_batch(self):
        """Không chia cho 65; nhân đôi batch không làm thay đổi mean loss."""
        scores = torch.full((1, 65), .5, dtype=torch.float64)
        ids = torch.tensor([64])
        actual = self.loss(scores, ids)
        self.assertAlmostEqual(actual.item(), .4 ** 2 + 64 * .5 * .4 ** 2, places=12)
        torch.testing.assert_close(actual, self.loss(scores.repeat(4, 1), ids.repeat(4)))
        mixed = torch.cat((scores, torch.zeros_like(scores)))
        self.assertAlmostEqual(self.loss(mixed, ids.repeat(2)).item(), (actual.item() + .81) / 2)

    def test_boundaries(self):
        """Các biên margin 0/0.1/0.9/1 có loss đúng và gradient hữu hạn."""
        for value in (0., .1, .9, 1.):
            with self.subTest(score=value):
                scores = torch.full((1, 65), value, dtype=torch.float64, requires_grad=True)
                actual = self.loss(scores, torch.tensor([0]))
                expected = max(0., .9 - value) ** 2 + 64 * .5 * max(0., value - .1) ** 2
                self.assertAlmostEqual(actual.item(), expected, places=12)
                actual.backward()
                self.assertTrue(scores.grad.isfinite().all())

    def test_perfect_scores_have_zero_loss(self):
        scores = torch.zeros(2, 65)
        ids = torch.tensor([0, 64])
        scores[torch.arange(2), ids] = 1.
        self.assertEqual(self.loss(scores, ids).item(), 0.)

    def test_backward_matches_derivative_and_gradcheck(self):
        """Gradient không detach; đạo hàm đúng cả lớp thật và 64 lớp còn lại."""
        scores = torch.full((2, 65), .5, dtype=torch.float64, requires_grad=True)
        ids = torch.tensor([3, 64])
        self.loss(scores, ids).backward()
        expected = torch.full_like(scores, .2)
        expected[torch.arange(2), ids] = -.4
        torch.testing.assert_close(scores.grad, expected)
        self.assertTrue(torch.autograd.gradcheck(lambda x: self.loss(x, ids), (scores,), fast_mode=True))

    def test_float_dtypes_and_cpu_autocast(self):
        """FP16/BF16 tích lũy bằng FP32; FP32/64 giữ dtype và có backward."""
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                scores = torch.full((3, 65), .5, dtype=dtype, requires_grad=True)
                ids = torch.tensor([0, 3, 64])
                actual = self.loss(scores, ids)
                expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                self.assertEqual(actual.dtype, expected_dtype)
                self.assertEqual(actual.device, scores.device)
                torch.testing.assert_close(actual, torch.tensor(5.28, dtype=expected_dtype))
                actual.backward()
                self.assertEqual(scores.grad.dtype, dtype)
                self.assertTrue(scores.grad.isfinite().all())
                self.assertGreater(scores.grad.abs().sum().item(), 0)
        with torch.autocast("cpu", dtype=torch.float16):
            actual = self.loss(torch.full((1, 65), .5), torch.tensor([3]))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertAlmostEqual(actual.item(), 5.28, places=5)

    def test_integer_label_dtypes_and_edges(self):
        for name in ("uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64"):
            if not hasattr(torch, name):
                continue
            with self.subTest(dtype=name):
                labels = torch.tensor([0, 64], dtype=getattr(torch, name))
                self.assertAlmostEqual(self.loss(torch.zeros(2, 65), labels).item(), .81, places=6)

    def test_invalid_scores(self):
        for scores in (None, [[0.] * 65], torch.zeros(1, 65, dtype=torch.int64),
                       torch.zeros(1, 65, dtype=torch.bool), torch.zeros(1, 65, dtype=torch.complex64)):
            with self.subTest(scores=str(type(scores))), self.assertRaises(TypeError):
                self.loss(scores, torch.tensor([0]))
        for shape in ((65,), (1, 64), (1, 66), (1, 65, 1), (0, 65)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.loss(torch.zeros(shape), torch.tensor([0]))
        for value in (float("nan"), float("inf"), -float("inf"), -.1):
            scores = torch.zeros(1, 65)
            scores[0, 4] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.loss(scores, torch.tensor([0]))

    def test_invalid_class_ids(self):
        scores = torch.zeros(1, 65)
        for labels in (None, [0], torch.tensor([0.]), torch.tensor([True]),
                       torch.tensor([float("nan")]), torch.tensor([float("inf")]),
                       torch.tensor([0j])):
            with self.subTest(labels=labels), self.assertRaises(TypeError):
                self.loss(scores, labels)
        for labels in (torch.tensor(0), torch.tensor([[0]]), torch.tensor([0, 1]),
                       torch.tensor([], dtype=torch.int64), torch.tensor([-1]), torch.tensor([65]),
                       torch.tensor([2**64 - 1], dtype=torch.uint64)):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                self.loss(scores, labels)
        with self.assertRaisesRegex(ValueError, "same device"):
            self.loss(scores, torch.empty(1, dtype=torch.int64, device="meta"))

    def test_custom_parameters_and_validation(self):
        actual = MarginLoss(m_plus=.8, m_minus=.2, lambda_=.25)(
            torch.full((1, 65), .5, dtype=torch.float64), torch.tensor([0]))
        self.assertAlmostEqual(actual.item(), .3 ** 2 + 64 * .25 * .3 ** 2, places=12)
        for name in ("m_plus", "m_minus", "lambda_"):
            for value in (True, "0.5", None):
                with self.subTest(name=name, value=value), self.assertRaises(TypeError):
                    MarginLoss(**{name: value})
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    MarginLoss(**{name: value})
        for parameters in ({"m_minus": -.1}, {"m_plus": .1}, {"m_plus": 0.}, {"lambda_": -.5}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                MarginLoss(**parameters)

    def test_config_instantiates_loss_and_marks_proposals(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "configs" / "p04_pilot_v1.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(root / config["config_id"], path)
        self.assertEqual(config["input_spec"]["class_count"], CLASS_COUNT)
        self.assertEqual(config["input_spec"]["image_shape"], [1, 36, 36])
        self.assertEqual(config["loss"]["reduction"], "sum_classes_mean_batch")
        self.assertEqual(config["loss"]["parameters"],
                         {"m_plus": .9, "m_minus": .1, "lambda_": .5})
        module_name, class_name = config["loss"]["import_path"].rsplit(".", 1)
        loss_class = getattr(importlib.import_module(module_name), class_name)
        self.assertIs(loss_class, MarginLoss)
        configured = loss_class(**config["loss"]["parameters"])
        # Score 0.5 kích hoạt cả penalty lớp thật và 64 lớp còn lại.
        scores = torch.full((2, 65), .5, dtype=torch.float64, requires_grad=True)
        actual = configured(scores, torch.tensor([3, 64]))
        expected = (.9 - .5) ** 2 + 64 * .5 * (.5 - .1) ** 2
        self.assertAlmostEqual(actual.item(), expected, places=12)
        actual.backward()
        self.assertTrue(scores.grad.isfinite().all())
        self.assertEqual(config["training_pilot"]["status"], "proposed_requires_owner_decision")
        self.assertEqual(config["selection"]["split"], "val")
        self.assertTrue((root / config["data"]["generator_config_id"]).is_file())
        self.assertIsNone(config["data"]["train_manifest"])
        self.assertIsNone(config["data"]["val_manifest"])


if __name__ == "__main__":
    unittest.main()
