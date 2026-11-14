import unittest
import numpy as np

from overlap_digits.data.split import (
    assert_no_source_leakage, assert_source_split_integrity,
    stratified_split_indices,
)


class SplitTests(unittest.TestCase):
    def test_stratified_split_is_deterministic_and_disjoint(self):
        labels = np.repeat(np.arange(10), 100)
        train_a, val_a = stratified_split_indices(labels, val_size=100, seed=42)
        train_b, val_b = stratified_split_indices(labels, val_size=100, seed=42)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertEqual(len(train_a), 900)
        self.assertEqual(len(val_a), 100)
        self.assertFalse(set(train_a) & set(val_a))
        self.assertEqual(set(np.asarray(labels)[val_a].tolist()), set(range(10)))

    def test_invalid_float_and_bool_labels_rejected(self):
        with self.assertRaises(TypeError):
            stratified_split_indices([0, 1.0, 2, 3, 4, 5, 6, 7, 8, 9] * 2, val_size=2)
        with self.assertRaises(TypeError):
            stratified_split_indices([0, True, 2, 3, 4, 5, 6, 7, 8, 9] * 2, val_size=2)

    def test_source_leakage_between_splits_rejected(self):
        with self.assertRaises(ValueError):
            assert_source_split_integrity({
                "train": ["mnist_train:1"], "val": ["mnist_train:1"], "test": []
            })

    def test_manifest_source_and_group_leakage_rejected(self):
        records = [
            {"dataset_version": "v1", "sample_id": "a", "split": "train",
             "source_ids": ["real:1"], "source_group": "writer-1"},
            {"dataset_version": "v1", "sample_id": "b", "split": "test",
             "source_ids": ["real:2"], "source_group": "writer-1"},
        ]
        with self.assertRaisesRegex(ValueError, "source_group leakage"):
            assert_no_source_leakage(records)


if __name__ == "__main__":
    unittest.main()
