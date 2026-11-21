"""Kiểm thử giao diện tầng routing P03 độc lập với Conv/PrimaryCaps."""

import unittest

import torch

from overlap_digits.labels import decode_class_id, encode_labels
from overlap_digits.models.routing import (
    DigitCaps, capsule_lengths, decode_capsules, dynamic_routing, squash,
)


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(18)

    def test_squash_zero_gradient_and_norm(self):
        """Kiểm tra vector không, công thức squash và độ dài đầu ra nhỏ hơn 1."""
        x = torch.zeros(2, 8, requires_grad=True)
        y = squash(x)
        torch.testing.assert_close(y, torch.zeros_like(y))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        x = torch.randn(3, 8)
        squared = x.square().sum(-1, keepdim=True)
        expected = squared / (1 + squared) * x / (squared + 1e-8).sqrt()
        torch.testing.assert_close(squash(x), expected)
        self.assertTrue((squash(x).norm(dim=-1) < 1).all())

    def test_routing_matches_independent_reference(self):
        """Đối chiếu ba vòng với phép tính tham chiếu, tổng coupling theo lớp bằng 1."""
        votes = torch.randn(2, 4, 65, 16, dtype=torch.float64) * .2
        logits = torch.zeros(2, 4, 65, dtype=torch.float64)
        for iteration in range(3):
            coupling = logits.softmax(-1)
            total = torch.zeros(2, 65, 16, dtype=torch.float64)
            for child in range(4):
                total = total + coupling[:, child, :, None] * votes[:, child]
            output = squash(total)
            if iteration < 2:
                logits = logits + (votes * output[:, None]).sum(-1)
        actual, coefficients = dynamic_routing(votes, return_couplings=True)
        torch.testing.assert_close(actual, output)
        torch.testing.assert_close(coefficients, coupling)
        torch.testing.assert_close(coefficients.sum(-1), torch.ones(2, 4, dtype=torch.float64))
        self.assertGreater((coefficients - 1 / 65).abs().max().item(), 1e-6)

    def test_squash_fp16_zero_and_nonzero(self):
        """FP16 giữ dtype/device, không NaN tại không và khớp tham chiếu FP32."""
        for values in ([[0., 0.]], [[3., 4.]], [[.0001, -.0002]]):
            with self.subTest(values=values):
                x = torch.tensor(values, dtype=torch.float16, requires_grad=True)
                reference = x.detach().float().requires_grad_()
                squared = reference.square().sum(-1, keepdim=True)
                expected = squared / (1 + squared) * reference / (squared + 1e-8).sqrt()
                actual = squash(x)
                self.assertEqual(actual.dtype, x.dtype)
                self.assertEqual(actual.device, x.device)
                torch.testing.assert_close(actual, expected.half(), rtol=0, atol=0)
                actual.sum().backward()
                expected.sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                torch.testing.assert_close(x.grad, reference.grad.half())

    def test_squash_fp32_fp64_unchanged(self):
        """FP32/FP64 giữ nguyên công thức, dtype, device và gradient."""
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                x = torch.randn(3, 8, dtype=dtype, requires_grad=True)
                reference = x.detach().clone().requires_grad_()
                squared = reference.square().sum(-1, keepdim=True)
                expected = squared / (1 + squared) * reference / (squared + 1e-8).sqrt()
                actual = squash(x)
                self.assertEqual(actual.dtype, dtype)
                self.assertEqual(actual.device, x.device)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                actual.sum().backward()
                expected.sum().backward()
                torch.testing.assert_close(x.grad, reference.grad, rtol=0, atol=0)

    def test_routing_fp16_forward_backward(self):
        """Ba vòng routing FP16 cho đầu vào không và khác không có gradient hữu hạn."""
        for scale in (0., .2):
            with self.subTest(scale=scale):
                votes = (torch.randn(1, 4, 65, 16).half() * scale).requires_grad_()
                output, coupling = dynamic_routing(votes, return_couplings=True)
                self.assertEqual(output.dtype, votes.dtype)
                self.assertEqual(output.device, votes.device)
                self.assertTrue(torch.isfinite(output).all())
                torch.testing.assert_close(coupling.sum(-1), torch.ones(1, 4).half())
                output.float().sum().backward()
                self.assertTrue(torch.isfinite(votes.grad).all())
                if scale == 0:
                    torch.testing.assert_close(output, torch.zeros_like(output))
                else:
                    self.assertGreater(votes.grad.abs().sum().item(), 0)

    def test_digitcaps_fp16_and_cpu_autocast(self):
        """DigitCaps chạy half và CPU autocast; gradient tới đầu vào và trọng số."""
        for autocast in (False, True):
            for scale in (0., .2):
                with self.subTest(autocast=autocast, scale=scale):
                    model = DigitCaps() if autocast else DigitCaps().half()
                    x = (torch.randn(1, 800, 8, dtype=model.weight.dtype) * scale).requires_grad_()
                    with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
                        output = model(x)
                    self.assertEqual(output.shape, (1, 65, 16))
                    self.assertEqual(output.dtype, torch.float16)
                    self.assertEqual(output.device, x.device)
                    self.assertTrue(torch.isfinite(output).all())
                    output.float().sum().backward()
                    for gradient in (x.grad, model.weight.grad):
                        self.assertTrue(torch.isfinite(gradient).all())
                        if scale:
                            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_routing_autograd_and_one_iteration(self):
        """Kiểm tra công thức một vòng và gradient bằng sai phân số."""
        votes = (torch.randn(1, 2, 65, 16, dtype=torch.float64) * .1).requires_grad_()
        torch.testing.assert_close(
            dynamic_routing(votes, iterations=1), squash(votes.sum(dim=1) / 65)
        )
        self.assertTrue(torch.autograd.gradcheck(dynamic_routing, (votes,), fast_mode=True))

    def test_shapes_votes_and_multiple_batches(self):
        """Kiểm tra số tham số, phép biến đổi vote và shape với nhiều batch size."""
        model = DigitCaps()
        self.assertEqual(tuple(model.weight.shape), (800, 65, 8, 16))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 6656000)
        for batch in (1, 3):
            with self.subTest(batch=batch), torch.no_grad():
                x = torch.randn(batch, 800, 8) * .1
                votes = model.transform_votes(x)
                self.assertEqual(tuple(votes.shape), (batch, 800, 65, 16))
                torch.testing.assert_close(votes[0, 4, 6], x[0, 4] @ model.weight[4, 6])
                output = model(x)
                self.assertEqual(tuple(output.shape), (batch, 65, 16))
                self.assertEqual(tuple(capsule_lengths(output).shape), (batch, 65))
                self.assertTrue(torch.isfinite(output).all())

    def test_backward_and_optimizer_step(self):
        """Gradient hữu hạn, khác không; optimizer cập nhật được trọng số."""
        model = DigitCaps()
        x = (torch.randn(2, 800, 8) * .1).requires_grad_()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        before = model.weight.detach().clone()
        output = model(x)
        capsule_lengths(output).sum().backward()
        for gradient in (x.grad, model.weight.grad):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.weight))
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model(x)).all())

    def test_reset_and_batch_independence(self):
        """Các lần forward và các mẫu trong batch không rò rỉ trạng thái routing."""
        model = DigitCaps()
        x = torch.randn(2, 800, 8) * .1
        with torch.no_grad():
            first = model(x)
            model(torch.randn(3, 800, 8))
            torch.testing.assert_close(first, model(x), rtol=0, atol=0)
            torch.testing.assert_close(first[:1], model(x[:1]))
            zero = model(torch.zeros(1, 800, 8))
        torch.testing.assert_close(zero, torch.zeros_like(zero))
        self.assertEqual(list(model.named_buffers()), [])

    def test_decode_single_pair_and_repetition(self):
        """Argmax và mapping giải mã đúng nhãn đơn, đôi khác nhau và nhãn lặp."""
        capsules = torch.zeros(3, 65, 16)
        labels = [[3], [8, 3], [3, 3]]
        ids = [encode_labels(row) for row in labels]
        capsules[torch.arange(3), ids, 0] = .9
        torch.testing.assert_close(capsule_lengths(capsules).argmax(-1), torch.tensor(ids))
        self.assertEqual(decode_capsules(capsules), [decode_class_id(i) for i in ids])
        zero = torch.zeros(1, 65, 16, requires_grad=True)
        capsule_lengths(zero).sum().backward()
        self.assertTrue(torch.isfinite(zero.grad).all())

    def test_invalid_contracts(self):
        """Từ chối shape, kiểu đầu vào, số vòng và epsilon không hợp lệ."""
        model = DigitCaps()
        for x in (torch.zeros(2, 8), torch.zeros(1, 799, 8), torch.zeros(1, 800, 9)):
            with self.subTest(shape=x.shape), self.assertRaises(ValueError):
                model(x)
        with self.assertRaises(TypeError):
            model(torch.zeros(1, 800, 8, dtype=torch.int64))
        with self.assertRaises(ValueError):
            dynamic_routing(torch.zeros(1, 2, 65))
        for iterations in (0, -1, True, 1.5):
            with self.subTest(iterations=iterations), self.assertRaises(ValueError):
                dynamic_routing(torch.zeros(1, 2, 65, 16), iterations=iterations)
        for epsilon in (0, -1, float("nan"), float("inf")):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                squash(torch.zeros(2, 8), eps=epsilon)


if __name__ == "__main__":
    unittest.main()
