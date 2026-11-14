import unittest

from overlap_digits.data.report import build_dataset_report


def record(sample_id, split, labels, overlap_bin=None):
    return {
        "dataset_version": "test-v1", "sample_id": sample_id, "split": split,
        "domain": "synthetic", "labels": labels,
        "class_id": 3 if len(labels) == 1 else (37 if labels == [3, 3] else 42),
        "digit_count": len(labels), "source_ids": [f"mnist_train:{sample_id}"] if split != "test"
                       else [f"mnist_test:{sample_id}"],
        "source_group": None, "overlap_bin": overlap_bin,
    }


class ReportTests(unittest.TestCase):
    def test_report_has_all_65_classes_and_group_counts(self):
        rows = [
            record("1", "train", [3]),
            record("2", "train", [3, 3], "high"),
            record("3", "val", [3, 8], "medium"),
            record("4", "test", [3, 8], "none"),
        ]
        report = build_dataset_report(rows)
        self.assertEqual(len(report["class_counts_65"]), 65)
        self.assertEqual(report["split_counts"], {"train": 2, "val": 1, "test": 1})
        self.assertEqual(report["sample_types"]["single"], 1)
        self.assertEqual(report["sample_types"]["pair_same_label"], 1)
        self.assertEqual(report["sample_types"]["pair_different_labels"], 2)
        self.assertEqual(report["pair_overlap_bins"]["high"], 1)
        self.assertEqual(report["pair_overlap_bins"]["medium"], 1)


if __name__ == "__main__":
    unittest.main()
