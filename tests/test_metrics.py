"""Kiểm thử metrics bằng nhãn giả và kỳ vọng tính tay, không cần model hoặc dataset."""

import copy
import unittest

from overlap_digits.labels import CLASS_COUNT, CLASS_TO_LABELS, encode_labels
from overlap_digits.metrics import all_label_accuracy, digit_count_accuracy


class MetricsTests(unittest.TestCase):
    """Đối chiếu hai định nghĩa, mọi lớp và validation của Prediction CSV v1."""

    def assert_metrics(self, true_ids, pred_ids, expected, statuses=None):
        """Kiểm tra hai giá trị, kiểu float và miền [0,1] với cùng batch."""
        for metric, wanted in zip((all_label_accuracy, digit_count_accuracy), expected):
            with self.subTest(metric=metric.__name__):
                actual = metric(true_ids, pred_ids, statuses)
                self.assertIs(type(actual), float)
                self.assertGreaterEqual(actual, 0.)
                self.assertLessEqual(actual, 1.)
                self.assertAlmostEqual(actual, wanted)

    def assert_rejected(self, exception, true_ids, pred_ids, statuses=None):
        """Input sai phải bị cả hai public API từ chối đúng loại exception."""
        for metric in (all_label_accuracy, digit_count_accuracy):
            with self.subTest(metric=metric.__name__):
                with self.assertRaises(exception):
                    metric(true_ids, pred_ids, statuses)

    def test_required_mapping_examples(self):
        """Giữ cặp lặp, bỏ thứ tự cặp và tách đúng all-label với digit-count."""
        examples = [
            ([3], [3], (1., 1.)),
            ([3], [3, 3], (0., 0.)),
            ([3, 8], [8, 3], (1., 1.)),
            ([3, 8], [3, 3], (0., 1.)),
            ([3, 3], [3, 3], (1., 1.)),
            ([3, 8], [8], (0., 0.)),
        ]
        for truth, prediction, expected in examples:
            with self.subTest(truth=truth, prediction=prediction):
                self.assert_metrics([encode_labels(truth)], [encode_labels(prediction)], expected)

    def test_six_sample_hand_calculation(self):
        """Sáu mẫu bắt buộc cho all-label=3/6, digit-count=4/6; error không bị loại."""
        truths = [[3], [3], [3, 8], [3, 8], [3, 3], [1, 2]]
        predictions = [[3], [3, 3], [8, 3], [3, 3], [3, 3]]
        true_ids = [encode_labels(row) for row in truths]
        pred_ids = [encode_labels(row) for row in predictions] + [None]
        self.assert_metrics(true_ids, pred_ids, (.5, 4 / 6), ["ok"] * 5 + ["error"])

    def test_all_correct_and_all_wrong(self):
        """Batch toàn đúng đạt1; batch sai cả nhãn lẫn số lượng đạt0."""
        ids = list(range(CLASS_COUNT))
        self.assert_metrics(ids, ids.copy(), (1., 1.))
        self.assert_metrics([encode_labels(x) for x in [[3], [3, 3], [3, 8]]],
                            [encode_labels(x) for x in [[3, 3], [3], [8]]], (0., 0.))

    def test_same_count_wrong_values(self):
        """Sai giá trị cả batch vẫn có thể đúng toàn bộ số lượng chữ số."""
        truth = [encode_labels([3]), encode_labels([3, 8])]
        pred = [encode_labels([8]), encode_labels([1, 1])]
        self.assert_metrics(truth, pred, (0., 1.))

    def test_error_rows_stay_in_denominator(self):
        """Một đúng và hai error cho1/3; không được báo1 do lọc error."""
        self.assert_metrics([3, 37, 42], [3, None, None], (1 / 3, 1 / 3),
                            ["ok", "error", "error"])

    def test_all_error_rows(self):
        """Batch toàn lỗi hợp lệ trả0 cho cả hai chỉ số."""
        self.assert_metrics([3, 37], [None, None], (0., 0.), ["error", "error"])

    def test_repeating_batch_keeps_mean(self):
        """Lặp batch không đổi tỷ lệ; không chia thêm2 hoặc tính tổng số đúng."""
        truth, pred, statuses = [3, 37, 42], [3, None, 37], ["ok", "error", "ok"]
        self.assert_metrics(truth * 7, pred * 7, (1 / 3, 2 / 3), statuses * 7)

    def test_list_tuple_defaults_and_input_not_mutated(self):
        """List/tuple và default statuses tương đương; mọi input được giữ nguyên."""
        truth, pred, statuses = [3, 42, 37], [3, 37, None], ["ok", "ok", "error"]
        before = copy.deepcopy((truth, pred, statuses))
        self.assert_metrics(truth, pred, (1 / 3, 2 / 3), statuses)
        self.assertEqual((truth, pred, statuses), before)
        self.assert_metrics(tuple(truth), tuple(pred), (1 / 3, 2 / 3), tuple(statuses))
        self.assert_metrics([3, 42], [3, 37], (.5, 1.))
        self.assert_metrics((3, 42), (3, 37), (.5, 1.), ("ok", "ok"))

    def test_all_65_by_65_pairs(self):
        """Duyệt4225 cặp; kỳ vọng lấy từ mapping chính thức, không tạo bảng mới."""
        for true_id, labels in enumerate(CLASS_TO_LABELS):
            for pred_id, predicted in enumerate(CLASS_TO_LABELS):
                with self.subTest(true_id=true_id, pred_id=pred_id):
                    self.assert_metrics([true_id], [pred_id],
                                        (float(labels == predicted), float(len(labels) == len(predicted))))

    def test_empty_and_length_mismatch(self):
        """Từ chối batch rỗng, thiếu prediction hoặc thiếu/thừa status."""
        for args in [([], [], None), ((), (), ()), ([3], [], None),
                     ([3], [3, 4], None), ([3], [3], []), ([3], [3], ["ok", "ok"])]:
            with self.subTest(args=args):
                self.assert_rejected(ValueError, *args)

    def test_invalid_containers(self):
        """Không nhận string, dict, set, generator hoặc scalar thay list/tuple."""
        for bad in (None, "3", {0: 3}, {3}, 3, iter([3])):
            with self.subTest(kind=type(bad)):
                self.assert_rejected(TypeError, bad, [3])
                self.assert_rejected(TypeError, [3], bad)
        for bad in ("ok", {"ok"}, {"status": "ok"}, 1, iter(["ok"])):
            self.assert_rejected(TypeError, [3], [3], bad)

    def test_invalid_class_id_types(self):
        """Không ép bool/float/string/None thành ID, kể cả nhãn thật của error row."""
        for bad in (True, False, 3., "3", None, [3]):
            with self.subTest(bad=bad):
                self.assert_rejected(TypeError, [bad], [3])
                self.assert_rejected(TypeError, [3], [bad])
                self.assert_rejected(TypeError, [bad], [None], ["error"])

    def test_out_of_range_ids(self):
        """True/pred ID ngoài0..64 bị từ chối, không wrap hoặc clip."""
        for bad in (-1, CLASS_COUNT, 10**50):
            self.assert_rejected(ValueError, [bad], [3])
            self.assert_rejected(ValueError, [3], [bad])
            self.assert_rejected(ValueError, [bad], [None], ["error"])

    def test_status_validation(self):
        """Chỉ nhận chính xác chuỗi ok/error, không chuẩn hóa hoặc suy đoán."""
        for bad in (None, True, 1, ["ok"]):
            self.assert_rejected(TypeError, [3], [3], [bad])
        for bad in ("", "OK", "pending", " error", "error "):
            self.assert_rejected(ValueError, [3], [3], [bad])

    def test_error_prediction_must_be_none(self):
        """Error có ID là sai schema; chuỗi rỗng CSV phải được bên đọc chuyển None."""
        for bad in (3, True, "3", "", -1):
            self.assert_rejected(ValueError, [3], [bad], ["error"])
        self.assert_rejected(TypeError, [3], [None], ["ok"])

    def test_invalid_input_does_not_mutate(self):
        """Validation thất bại cũng không sửa input người gọi."""
        truth, pred, statuses = [3], [37], ["error"]
        before = copy.deepcopy((truth, pred, statuses))
        self.assert_rejected(ValueError, truth, pred, statuses)
        self.assertEqual((truth, pred, statuses), before)


if __name__ == "__main__":
    unittest.main()
