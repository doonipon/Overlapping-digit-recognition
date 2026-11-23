"""Kiểm thử Conv/PrimaryCaps bằng tensor giả, không cần MNIST hoặc GPU."""

import math
import unittest

import torch

from overlap_digits.models.primary_caps import ConvPrimaryCaps, _group_capsules
from overlap_digits.models.routing import squash


class PrimaryCapsTests(unittest.TestCase):
    """Đối chiếu kiến trúc, thứ tự vector và khả năng học qua gradient."""

    def setUp(self):
        """Cố định seed để trọng số và tensor giả tái lập trên cùng môi trường."""
        torch.manual_seed(42)
        self.model = ConvPrimaryCaps()

    def test_architecture_and_intermediate_shapes(self):
        """Conv đúng hợp đồng; hook xác minh ReLU chỉ nằm giữa hai Conv."""
        for conv, expected in ((self.model.conv1, (1, 64, (9, 9), (1, 1), (0, 0))),
                               (self.model.conv2, (64, 64, (9, 9), (2, 2), (0, 0)))):
            self.assertEqual((conv.in_channels, conv.out_channels, conv.kernel_size,
                              conv.stride, conv.padding), expected)
        captured = {}
        def first_hook(module, args, output):
            """Lưu đầu ra Conv1 để kiểm tra đầu vào Conv2 đúng là ReLU của nó."""
            captured['conv1'] = output
        def second_hook(module, args, output):
            """Lưu đầu vào/ra Conv2 mà không thay đổi tensor của forward."""
            captured['conv2_input'], captured['conv2'] = args[0], output
        handles = [self.model.conv1.register_forward_hook(first_hook),
                   self.model.conv2.register_forward_hook(second_hook)]
        try:
            actual = self.model(torch.randn(2, 1, 36, 36))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(captured['conv1'].shape, (2, 64, 28, 28))
        self.assertEqual(captured['conv2'].shape, (2, 64, 10, 10))
        torch.testing.assert_close(captured['conv2_input'], captured['conv1'].clamp_min(0))
        # So sánh từ Conv2 thô để phát hiện activation hoặc tầng dư sau Conv2.
        torch.testing.assert_close(actual, squash(_group_capsules(captured['conv2'])))
        self.assertEqual(list(self.model.children()), [self.model.conv1, self.model.conv2])

    def test_negative_conv2_values_are_not_relu_clipped(self):
        """Conv2 âm xác định phải còn âm sau squash; ReLU dư sẽ làm test lỗi."""
        with torch.no_grad():
            self.model.conv2.weight.zero_()
            self.model.conv2.bias.fill_(-0.5)
            output = self.model(torch.zeros(1, 1, 36, 36))
        self.assertTrue((output < 0).all())

    def test_forward_batches_finite_norm_dtype_device(self):
        """Batch 1/2/4 đều có 800 vector hữu hạn, norm<1 và giữ dtype/device."""
        for batch_size in (1, 2, 4):
            with self.subTest(batch_size=batch_size), torch.no_grad():
                images = torch.rand(batch_size, 1, 36, 36)
                output = self.model(images)
                self.assertEqual(output.shape, (batch_size, 800, 8))
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue((output.norm(dim=-1) < 1).all())
                self.assertEqual(output.dtype, images.dtype)
                self.assertEqual(output.device, images.device)

    def test_grouping_all_capsules_against_index_reference(self):
        """Đối chiếu toàn bộ n/h/w/g/d bằng chỉ số, độc lập reshape/permute."""
        feature_map = torch.arange(2 * 64 * 10 * 10, dtype=torch.float32).reshape(2, 64, 10, 10)
        expected = torch.empty(2, 800, 8)
        for n in range(2):
            for h in range(10):
                for w in range(10):
                    for g in range(8):
                        for d in range(8):
                            expected[n, (h * 10 + w) * 8 + g, d] = feature_map[n, g * 8 + d, h, w]
        torch.testing.assert_close(_group_capsules(feature_map), expected, rtol=0, atol=0)

    def test_squash_zero_and_finite_zero_gradient(self):
        """Vector zero phải ra zero, không gây NaN ở forward hoặc backward."""
        vectors = torch.zeros(2, 3, 8, requires_grad=True)
        output = squash(vectors)
        torch.testing.assert_close(output, torch.zeros_like(vectors), rtol=0, atol=0)
        output.sum().backward()
        self.assertIsNotNone(vectors.grad)
        self.assertTrue(torch.isfinite(vectors.grad).all())

    def test_squash_formula_direction_and_last_axis(self):
        """Tham chiếu Python scalar kiểm tra công thức, hướng và đúng trục cuối."""
        vectors = torch.tensor([[[3., 4., 0.], [-1., 2., -2.]],
                                [[1e-6, -2e-6, 1e-6], [0.5, -0.25, 0.75]]])
        for eps in (1e-8, 1e-4):
            with self.subTest(eps=eps):
                expected = torch.empty_like(vectors)
                for n in range(2):
                    for i in range(2):
                        values = vectors[n, i].tolist()
                        squared_norm = sum(value * value for value in values)
                        scale = squared_norm / (1 + squared_norm) / math.sqrt(squared_norm + eps)
                        expected[n, i] = torch.tensor([scale * value for value in values])
                output = squash(vectors, eps)
                self.assertEqual(output.shape, vectors.shape)
                torch.testing.assert_close(output, expected, rtol=1e-6, atol=1e-20)
                torch.testing.assert_close(output / output.norm(dim=-1, keepdim=True),
                                           vectors / vectors.norm(dim=-1, keepdim=True), rtol=1e-6, atol=1e-7)
                self.assertTrue((output.norm(dim=-1) < 1).all())
        torch.testing.assert_close(squash(vectors), squash(vectors, 1e-8), rtol=0, atol=0)

    def test_squash_rejects_invalid_arguments(self):
        """Từ chối tensor không thực và epsilon không dương/hữu hạn."""
        for value in (None, [1.], torch.ones(2, dtype=torch.int64), torch.ones(2, dtype=torch.complex64)):
            with self.subTest(value=type(value)), self.assertRaises(TypeError):
                squash(value)
        for eps in (True, 0, -1, float('nan'), float('inf'), -float('inf')):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                squash(torch.ones(2, 8), eps)
        for eps in (None, 'small'):
            with self.subTest(eps=eps), self.assertRaises(TypeError):
                squash(torch.ones(2, 8), eps)

    def test_backward_has_finite_nonzero_gradients(self):
        """Loss giả kiểm tra input và hai Conv đều nhận gradient hữu hạn, khác zero."""
        images = torch.rand(2, 1, 36, 36, requires_grad=True)
        self.model(images).square().mean().backward()
        for name, tensor in (('images', images), ('conv1', self.model.conv1.weight),
                             ('conv2', self.model.conv2.weight)):
            with self.subTest(name=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(torch.isfinite(tensor.grad).all())
                self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_optimizer_step_updates_both_convolutions(self):
        """Một bước SGD phải đổi trọng số cả hai Conv; không phải training thật."""
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        before = [conv.weight.detach().clone() for conv in (self.model.conv1, self.model.conv2)]
        optimizer.zero_grad()
        self.model(torch.rand(2, 1, 36, 36)).square().mean().backward()
        optimizer.step()
        for old, conv in zip(before, (self.model.conv1, self.model.conv2)):
            self.assertFalse(torch.equal(old, conv.weight))
            self.assertTrue(torch.isfinite(conv.weight).all())

    def test_invalid_inputs_are_rejected(self):
        """Input sai phải báo lỗi rõ, không tự resize, đổi dtype hoặc số kênh."""
        for value in (None, [], torch.ones(1, 1, 36, 36, dtype=torch.int64),
                      torch.ones(1, 1, 36, 36, dtype=torch.bool)):
            with self.subTest(value=type(value)), self.assertRaisesRegex(TypeError, 'floating point'):
                self.model(value)
        for shape in ((1, 36, 36), (1, 3, 36, 36), (1, 1, 28, 28), (0, 1, 36, 36), (1, 1, 36, 36, 1)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, 'N > 0'):
                self.model(torch.empty(shape))


if __name__ == '__main__':
    unittest.main()
