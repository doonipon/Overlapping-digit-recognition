"""Contract checks for the 65-class label mapping."""

import unittest

from overlap_digits.labels import (
    CLASS_COUNT,
    CLASS_TO_LABELS,
    LABELS_TO_CLASS,
    decode_class_id,
    encode_labels,
    normalize_labels,
)


class LabelMappingTests(unittest.TestCase):
    def test_all_classes_are_unique_and_round_trip(self):
        self.assertEqual(CLASS_COUNT, 65)
        self.assertEqual(len(CLASS_TO_LABELS), 65)
        self.assertEqual(len(set(CLASS_TO_LABELS)), 65)
        self.assertEqual(len(LABELS_TO_CLASS), 65)
        for class_id, labels in enumerate(CLASS_TO_LABELS):
            with self.subTest(class_id=class_id):
                self.assertEqual(encode_labels(list(labels)), class_id)
                self.assertEqual(decode_class_id(class_id), list(labels))

    def test_required_ids_and_order(self):
        self.assertEqual(decode_class_id(0), [0])
        self.assertEqual(decode_class_id(9), [9])
        self.assertEqual(decode_class_id(10), [0, 0])
        self.assertEqual(decode_class_id(19), [0, 9])
        self.assertEqual(decode_class_id(20), [1, 1])
        self.assertEqual(decode_class_id(64), [9, 9])
        self.assertEqual(encode_labels([3, 8]), 42)
        self.assertEqual(encode_labels([3, 3]), 37)

    def test_order_duplicates_and_count_are_preserved(self):
        self.assertEqual(normalize_labels([8, 3]), [3, 8])
        self.assertEqual(encode_labels([8, 3]), encode_labels([3, 8]))
        self.assertNotEqual(encode_labels([3]), encode_labels([3, 3]))
        self.assertEqual(decode_class_id(encode_labels([3, 3])), [3, 3])
        decoded = decode_class_id(42)
        decoded[0] = 9
        self.assertEqual(decode_class_id(42), [3, 8])
        original = [8, 3]
        normalize_labels(original)
        self.assertEqual(original, [8, 3])

    def test_invalid_labels_are_rejected(self):
        for bad in ([], [1, 2, 3], [-1], [10], [True], [3.0], ["3"], "3", None):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                encode_labels(bad)

    def test_invalid_class_ids_are_rejected(self):
        for bad in (-1, 65, True, 3.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                decode_class_id(bad)


if __name__ == "__main__":
    unittest.main()
