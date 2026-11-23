"""Kiểm thử CapsNet tích hợp bằng tensor giả CPU float32, không huấn luyện thật."""

import unittest

import torch

from overlap_digits.labels import encode_labels
from overlap_digits.models import (
    CapsNet, ConvPrimaryCaps, DigitCaps, capsule_lengths, decode_capsules,
    dynamic_routing, squash,
)
from overlap_digits.models.routing import squash as routing_squash


class CapsNetTests(unittest.TestCase):
    """Kiểm tra hợp đồng tensor, routing và gradient qua toàn bộ hai khối P03."""

    @classmethod
    def setUpClass(cls):
        """Giới hạn hai CPU threads cho tests nhỏ và ghi nhớ cấu hình để phục hồi."""
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        """Không để cấu hình threads của nhóm tests ảnh hưởng các tác vụ sau."""
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        """Khởi tạo model và dữ liệu giả tái lập, độc lập thứ tự các tests."""
        torch.manual_seed(42)
        self.model = CapsNet()

    def test_package_exports_and_parameter_registration(self):
        """Hai khối được đăng ký đầy đủ, không thêm tầng và không nhân đôi squash."""
        self.assertIsInstance(self.model.primary_caps, ConvPrimaryCaps)
        self.assertIsInstance(self.model.digit_caps, DigitCaps)
        self.assertEqual(list(self.model._modules), ['primary_caps', 'digit_caps'])
        expected = {'primary_caps.conv1.weight', 'primary_caps.conv1.bias',
                    'primary_caps.conv2.weight', 'primary_caps.conv2.bias', 'digit_caps.weight'}
        self.assertEqual(set(dict(self.model.named_parameters())), expected)
        parameter_ids = {id(p) for p in self.model.parameters()}
        for weight in self.weights():
            self.assertIn(id(weight), parameter_ids)
        self.assertIs(squash, routing_squash)

    def weights(self):
        """Trả ba tensor trọng số chính cần kiểm tra gradient và optimizer."""
        return (self.model.primary_caps.conv1.weight,
                self.model.primary_caps.conv2.weight, self.model.digit_caps.weight)

    def test_forward_batches_scores_and_finite_values(self):
        """Batch 1/2 trả Tensor capsule duy nhất; scores là chuẩn L2 không âm."""
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size), torch.no_grad():
                images = torch.rand(batch_size, 1, 36, 36)
                capsules = self.model(images)
                self.assertIsInstance(capsules, torch.Tensor)
                self.assertEqual(capsules.shape, (batch_size, 65, 16))
                self.assertEqual(capsules.dtype, torch.float32)
                self.assertEqual(capsules.device.type, 'cpu')
                self.assertTrue(torch.isfinite(capsules).all())
                scores = capsule_lengths(capsules)
                self.assertEqual(scores.shape, (batch_size, 65))
                self.assertTrue(torch.isfinite(scores).all())
                self.assertTrue((scores >= 0).all())
                torch.testing.assert_close(scores, torch.linalg.vector_norm(capsules, dim=-1))

    def test_pipeline_shapes_votes_and_couplings(self):
        """Hook ghi shape các tầng; API routing kiểm tra coupling trên 65 lớp."""
        shapes = {}
        def capture(name):
            """Tạo hook chỉ ghi shape, không giữ graph hoặc thay đổi output."""
            def hook(module, args, output):
                """Lưu các chiều tensor của module vừa chạy."""
                shapes[name] = tuple(output.shape)
            return hook
        modules = {'conv1': self.model.primary_caps.conv1,
                   'conv2': self.model.primary_caps.conv2,
                   'primary': self.model.primary_caps, 'digit': self.model.digit_caps}
        handles = [module.register_forward_hook(capture(name)) for name, module in modules.items()]
        try:
            with torch.no_grad():
                capsules = self.model(torch.rand(1, 1, 36, 36))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(shapes, {'conv1': (1, 64, 28, 28), 'conv2': (1, 64, 10, 10),
                                  'primary': (1, 800, 8), 'digit': (1, 65, 16)})
        self.assertEqual(capsule_lengths(capsules).shape, (1, 65))
        with torch.no_grad():
            primary = self.model.primary_caps(torch.rand(1, 1, 36, 36))
            votes = self.model.digit_caps.transform_votes(primary)
            self.assertEqual(votes.shape, (1, 800, 65, 16))
            output, couplings = dynamic_routing(votes, return_couplings=True)
        self.assertEqual(output.shape, (1, 65, 16))
        self.assertEqual(couplings.shape, (1, 800, 65))
        self.assertTrue(torch.isfinite(couplings).all())
        torch.testing.assert_close(couplings.sum(dim=-1), torch.ones(1, 800))

    def test_reset_and_batch_independence(self):
        """Forward xen kẽ không lưu routing state; từng ảnh khớp xử lý riêng."""
        images = torch.rand(2, 1, 36, 36)
        with torch.no_grad():
            expected = self.model(images)
            self.model(torch.rand(1, 1, 36, 36))
            torch.testing.assert_close(self.model(images), expected, rtol=0, atol=0)
            for index in range(2):
                torch.testing.assert_close(self.model(images[index:index+1]),
                                           expected[index:index+1], rtol=1e-5, atol=1e-8)
        self.assertEqual(list(self.model.named_buffers()), [])

    def test_controlled_decode_preserves_repetitions(self):
        """Capsule nhân tạo kiểm tra decode, không đòi model ngẫu nhiên dự đoán đúng."""
        labels = [[3], [3, 3], [3, 8], [8, 3]]
        ids = [encode_labels(value) for value in labels]
        self.assertEqual(ids, [3, 37, 42, 42])
        capsules = torch.zeros(4, 65, 16)
        capsules[torch.arange(4), ids, 0] = 0.9
        self.assertEqual(decode_capsules(capsules), [[3], [3, 3], [3, 8], [3, 8]])

    def test_end_to_end_backward(self):
        """Loss chuẩn L2 kiểm tra gradient thật tới ảnh, Conv1, Conv2 và DigitCaps."""
        images = torch.rand(1, 1, 36, 36, requires_grad=True)
        capsule_lengths(self.model(images)).sum().backward()
        for tensor in (images, *self.weights()):
            self.assertIsNotNone(tensor.grad)
            self.assertEqual(tensor.grad.shape, tensor.shape)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_optimizer_updates_all_three_weights(self):
        """Một bước SGD cập nhật cả ba trọng số; không lưu model/checkpoint."""
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        before = [weight.detach().clone() for weight in self.weights()]
        optimizer.zero_grad()
        capsule_lengths(self.model(torch.rand(1, 1, 36, 36))).sum().backward()
        optimizer.step()
        for old, weight in zip(before, self.weights()):
            self.assertFalse(torch.equal(old, weight))
            self.assertTrue(torch.isfinite(weight).all())

    def test_invalid_inputs_use_primary_contract(self):
        """Từ chối input sai bằng validation của PrimaryCaps, không tự sửa ảnh."""
        for value in (None, [], torch.zeros(1, 1, 36, 36, dtype=torch.int64)):
            with self.subTest(value=type(value)), self.assertRaises(TypeError):
                self.model(value)
        for shape in ((1, 3, 36, 36), (1, 1, 28, 28), (1, 36, 36), (0, 1, 36, 36)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.model(torch.zeros(shape))


if __name__ == '__main__':
    unittest.main()
