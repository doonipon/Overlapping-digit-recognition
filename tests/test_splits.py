"""Kiểm thử hợp đồng chia nguồn; không cần tải MNIST hoặc sinh ảnh."""

from collections import Counter
import importlib.util
import random
import unittest

from overlap_digits.data.splits import (
    assert_source_membership,
    build_mnist_source_split_registry as build,
    source_split_registry_fingerprint as fingerprint,
    validate_source_split_registry as validate,
)


class SourceSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Dùng số lượng nhãn giả không đều để kiểm tra phân tầng và phần dư bằng nhau.
        cls.counts = [5991, 5991, 5992, 5993, 5994, 5995, 5996, 5997, 5998, 6053]
        cls.labels = [d for d, n in enumerate(cls.counts) for _ in range(n)]
        cls.test_labels = [d for d in range(10) for _ in range(1000)]
        cls.registry = build(cls.labels, cls.test_labels, seed=17)

    def mutable_registry(self):
        return {s: list(ids) for s, ids in self.registry.items()}

    def record(self, split, ids):
        return {"domain": "synthetic", "split": split, "source_ids": ids}

    def test_sizes_isolation_coverage_and_original_indices(self):
        r = self.registry
        self.assertEqual([len(r[s]) for s in ("train", "val", "test")], [54000, 6000, 10000])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(set(r[a]) & set(r[b]))
        self.assertEqual(set(r["train"]) | set(r["val"]),
                         {f"mnist-train-{i:06d}" for i in range(60000)})
        self.assertEqual(r["test"], tuple(f"mnist-test-{i:06d}" for i in range(10000)))
        for ids in r.values():
            self.assertEqual(tuple(sorted(ids)), ids)
        self.assertIsNone(validate(r))

    def test_stratification_largest_remainder_and_ties(self):
        counts = Counter(self.labels[int(s.rsplit("-", 1)[1])] for s in self.registry["val"])
        self.assertEqual([counts[d] for d in range(10)],
                         [599, 599, 599, 599, 599, 600, 600, 600, 600, 605])
        for d in range(10):
            self.assertLessEqual(abs(counts[d] - self.counts[d] / 10), 1)

    def test_reproducibility_and_no_input_or_global_rng_mutation(self):
        before = list(self.labels)
        state = random.getstate()
        other = build(iter(self.labels), iter(self.test_labels), seed=17)
        self.assertEqual(other, self.registry)
        self.assertEqual(fingerprint(other), fingerprint(self.registry))
        self.assertEqual(random.getstate(), state)
        self.assertEqual(self.labels, before)

    def test_equal_remainders_award_places_to_lower_digits(self):
        counts = [5995] * 9 + [6045]
        labels = [d for d, n in enumerate(counts) for _ in range(n)]
        r = build(labels, self.test_labels, seed=17)
        actual = Counter(labels[int(s[-6:])] for s in r["val"])
        self.assertEqual([actual[d] for d in range(10)],
                         [600, 600, 600, 600, 600, 599, 599, 599, 599, 604])

    def test_different_seeds_preserve_contract_and_stratification(self):
        for seed in (0, 42):
            r = build(self.labels, self.test_labels, seed=seed)
            validate(r)
            self.assertEqual(Counter(self.labels[int(s[-6:])] for s in r["val"]),
                             Counter(self.labels[int(s[-6:])] for s in self.registry["val"]))

    def test_fingerprint_is_order_independent_and_detects_membership_change(self):
        reordered = {s: reversed(self.registry[s]) for s in ("test", "val", "train")}
        self.assertEqual(fingerprint(reordered), fingerprint(self.registry))
        r = self.mutable_registry()
        r["train"][0], r["val"][0] = r["val"][0], r["train"][0]
        self.assertNotEqual(fingerprint(r), fingerprint(self.registry))

    def test_invalid_label_values_in_both_partitions(self):
        for bad in (True, False, 3.0, float("nan"), -1, 10, "3", None, [3]):
            for partition in ("train", "test"):
                with self.subTest(bad=bad, partition=partition):
                    train, test = list(self.labels), list(self.test_labels)
                    (train if partition == "train" else test)[0] = bad
                    with self.assertRaises((TypeError, ValueError)):
                        build(train, test, seed=17)

    def test_invalid_label_containers_and_counts(self):
        for bad in (None, "0" * 60000, {}, self.labels[:-1], self.labels + [0]):
            with self.subTest(train=type(bad)), self.assertRaises((TypeError, ValueError)):
                build(bad, self.test_labels, seed=17)
        for bad in (None, {}, self.test_labels[:-1], self.test_labels + [0]):
            with self.subTest(test=type(bad)), self.assertRaises((TypeError, ValueError)):
                build(self.labels, bad, seed=17)

    def test_seed_is_explicit_strict_and_nonnegative(self):
        with self.assertRaises(TypeError):
            build(self.labels, self.test_labels)
        for seed in (True, 1.0, "17", None, -1):
            with self.subTest(seed=seed), self.assertRaises((TypeError, ValueError)):
                build(self.labels, self.test_labels, seed=seed)

    def test_invalid_registry_keys_and_containers(self):
        for bad in (None, [], {}, {**self.registry, "extra": ()},
                    {**self.registry, "train": "mnist-train-000000"},
                    {**self.registry, "train": None}):
            with self.subTest(bad=type(bad)), self.assertRaises((TypeError, ValueError)):
                validate(bad)

    def test_duplicate_leakage_missing_and_extra_sources(self):
        for kind in ("duplicate", "leakage", "missing", "extra"):
            r = self.mutable_registry()
            if kind == "duplicate": r["train"][0] = r["train"][1]
            elif kind == "leakage": r["val"][0] = r["train"][0]
            elif kind == "missing": r["test"].pop()
            else: r["test"].append(r["test"][0])
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate(r)

    def test_invalid_source_formats_ranges_and_partitions(self):
        for split, bad in (("train", "mnist-train-060000"), ("test", "mnist-test-010000"),
                           ("val", "mnist-test-000000"), ("test", "mnist-train-000000"),
                           ("train", "mnist-train-0000000"), ("train", "mnist-train-0"),
                           ("train", "mnist-train--00001"), ("train", "mnist-train-000000\n"),
                           ("train", None), ("train", 0)):
            r = self.mutable_registry()
            r[split][0] = bad
            with self.subTest(split=split, bad=bad), self.assertRaises(ValueError):
                validate(r)

    def test_iterable_registry_interface_and_valid_single_pair_membership(self):
        rows = [self.record(s, list(self.registry[s][:n]))
                for s in self.registry for n in (1, 2)]
        registry = {s: iter(ids) for s, ids in self.registry.items()}
        self.assertIsNone(assert_source_membership(iter(rows), registry))

    def test_wrong_split_single_without_other_manifest(self):
        with self.assertRaises(ValueError):
            assert_source_membership([self.record("val", [self.registry["train"][0]])], self.registry)

    def test_train_source_hidden_in_validation_pair(self):
        row = self.record("val", [self.registry["val"][0], self.registry["train"][0]])
        with self.assertRaises(ValueError):
            assert_source_membership([row], self.registry)

    def test_membership_rejects_bad_records_and_invalid_registry(self):
        for bad in (None, {}, {"domain": "real"}, self.record("dev", []),
                    self.record("train", []), self.record("train", "source"),
                    self.record("train", [None]), self.record("train", ["mnist-train-060000"])):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                assert_source_membership([bad], self.registry)
        with self.assertRaises(ValueError):
            assert_source_membership([], {})

    @unittest.skipUnless(importlib.util.find_spec("overlap_digits.data.manifest"),
                         "PR #17 Manifest validator not integrated on this branch")
    def test_existing_manifest_validator_rejects_repeated_pair_source(self):
        from overlap_digits.data.manifest import validate_manifest_record
        sid = self.registry["val"][0]
        row = dict(schema_version="1", dataset_version="unit-test-only", sample_id="pair",
                   domain="synthetic", split="val", labels=[3, 3], class_id=37, digit_count=2,
                   source_ids=[sid, sid], source_group=None, seed=17, offsets=[[4, 4], [4, 4]],
                   blend_mode="sum_clip", overlap_ratio=1.0, overlap_bin="high", overlap_pixels=1,
                   config_id="configs/unit-test-only.json", image_path=None,
                   label_status="pending", exclusion_reason=None)
        with self.assertRaisesRegex(ValueError, "distinct"):
            validate_manifest_record(row)


if __name__ == "__main__":
    unittest.main()
