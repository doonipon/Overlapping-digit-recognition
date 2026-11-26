"""Kiểm thử chọn batch overfit, không huấn luyện mô hình."""
import random
import unittest
from collections import Counter

import torch

from overlap_digits.labels import encode_labels
from overlap_digits.training.diagnostics import select_overfit_samples


def fixture():
    """Tạo các mẫu theo mapping chính thức và thêm mẫu ngoài train."""
    labels = [[0], [1], [2], [0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [0, 0], [1, 1], [2, 2]]
    return [
        {"sample_id": f"{split}-{i}-{j}", "split": split, "labels": digits,
         "class_id": encode_labels(digits), "digit_count": len(digits), "label_status": "verified"}
        for split in ("train", "val", "test") for i, digits in enumerate(labels) for j in range(2)
    ]


class OverfitSelectionTests(unittest.TestCase):
    def test_quota_class_and_train_only(self):
        records = fixture()
        selection = select_overfit_samples(records)
        self.assertEqual(len(selection), 8)
        self.assertEqual(Counter(row["group"] for row in selection),
                         {"single": 2, "different": 4, "repeated": 2})
        self.assertEqual(len({row["class_id"] for row in selection}), 8)
        self.assertEqual(len({row["sample_id"] for row in selection}), 8)
        for row in selection:
            self.assertEqual(records[row["index"]]["split"], "train")
            self.assertEqual(row["class_id"], encode_labels(row["labels"]))
            if row["group"] == "repeated":
                self.assertEqual(len(row["labels"]), 2)
                self.assertEqual(*row["labels"])

    def test_stable_seed_order_and_global_rng(self):
        records = fixture()
        state, torch_state = random.getstate(), torch.random.get_rng_state().clone()
        pick = lambda rows: [entry["sample_id"] for entry in select_overfit_samples(rows, seed=42)]
        expected = pick(records)
        self.assertEqual(expected, pick(records))
        self.assertEqual(expected, pick(list(reversed(records))))
        self.assertEqual(state, random.getstate())
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))

    def test_missing_group(self):
        records = [row for row in fixture()
                   if row["split"] != "train" or row["digit_count"] != 1]
        with self.assertRaisesRegex(ValueError, "single.*requires 2.*got 0"):
            select_overfit_samples(records)

    def test_not_enough_distinct_classes(self):
        records = [row for row in fixture()
                   if row["split"] != "train" or row["labels"] not in ([1, 1], [2, 2])]
        with self.assertRaisesRegex(ValueError, "repeated.*requires 2.*got 1"):
            select_overfit_samples(records)

    def test_pending_and_invalid_mapping(self):
        records = fixture()
        records[0]["label_status"] = "pending"
        self.assertNotIn(records[0]["sample_id"], {row["sample_id"] for row in select_overfit_samples(records)})
        records[1]["class_id"] = 64
        with self.assertRaisesRegex(ValueError, "Invalid label mapping"):
            select_overfit_samples(records)

    def test_duplicate_sample_id_fails(self):
        records = fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate train sample ID"):
            select_overfit_samples(records + [records[0]])
