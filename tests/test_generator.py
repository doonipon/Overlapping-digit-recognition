"""P02 MNIST generator and Manifest regression tests."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from overlap_digits.data.generator import generate_synthetic_sample, reconstruct_synthetic_sample, _overlap
from overlap_digits.data.manifest import validate_manifest_record, write_manifest_jsonl

def make_source(value, label):
    image=np.zeros((28,28),dtype=np.float32)
    image[5:23,8:19]=value
    return image,label

class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.sources={
            "mnist-train-000100":make_source(1.0,3),
            "mnist-train-000101":make_source(.8,3),
            "mnist-train-000102":make_source(1.0,8),
        }

    def test_single_image_and_manifest(self):
        image,record=generate_synthetic_sample(self.sources,["mnist-train-000100"],
            sample_id="single-1",split="train",seed=42)
        self.assertEqual(image.shape,(1,36,36))
        self.assertEqual(image.dtype,np.float32)
        self.assertGreaterEqual(float(image.min()),0)
        self.assertLessEqual(float(image.max()),1)
        self.assertEqual(record["labels"],[3])
        self.assertIsNone(record["overlap_ratio"])
        validate_manifest_record(record)

    def test_same_label_pair_uses_distinct_sources(self):
        _,record=generate_synthetic_sample(self.sources,["mnist-train-000100","mnist-train-000101"],
            sample_id="same-label-pair",split="train",seed=7,offsets=[[0,0],[0,0]])
        self.assertEqual(record["labels"],[3,3])
        self.assertEqual(record["class_id"],37)
        self.assertEqual(len(set(record["source_ids"])),2)
        self.assertEqual(record["overlap_ratio"],1.0)
        self.assertEqual(record["overlap_bin"],"high")
        validate_manifest_record(record)

    def test_pair_rejects_same_source(self):
        with self.assertRaises(ValueError):
            generate_synthetic_sample(self.sources,["mnist-train-000100"]*2,
                sample_id="bad",split="train",seed=1)

    def test_seed_is_deterministic_and_manifest_reconstructs(self):
        args=(self.sources,["mnist-train-000100","mnist-train-000102"])
        image1,record1=generate_synthetic_sample(*args,sample_id="replay",split="val",seed=2026)
        image2,record2=generate_synthetic_sample(*args,sample_id="replay",split="val",seed=2026)
        np.testing.assert_array_equal(image1,image2)
        self.assertEqual(record1,record2)
        np.testing.assert_array_equal(image1,reconstruct_synthetic_sample(self.sources,record1))

    def test_zero_overlap_bin(self):
        left=np.zeros((28,28),dtype=np.float32)
        right=np.zeros((28,28),dtype=np.float32)
        left[5:10,1:4]=1.0
        right[5:10,22:25]=1.0
        sources=dict(self.sources)
        sources["mnist-train-000103"]=(left,1)
        sources["mnist-train-000104"]=(right,2)
        _,record=generate_synthetic_sample(sources,["mnist-train-000103","mnist-train-000104"],
            sample_id="zero-overlap",split="val",seed=1,offsets=[[0,0],[0,0]])
        self.assertEqual(record["overlap_ratio"],0.0)
        self.assertEqual(record["overlap_bin"],"none")

    def test_invalid_source_shape_and_offset(self):
        invalid=dict(self.sources)
        invalid["mnist-train-000200"]=(np.zeros((27,28),dtype=np.float32),2)
        with self.assertRaises(ValueError):
            generate_synthetic_sample(invalid,["mnist-train-000200"],sample_id="bad",split="train",seed=1)
        with self.assertRaises(ValueError):
            generate_synthetic_sample(self.sources,["mnist-train-000100"],sample_id="bad",split="train",seed=1,offsets=[[9,0]])


    def test_locked_config_can_be_loaded(self):
        from overlap_digits.data.generator import GeneratorConfig
        config_path=Path(__file__).resolve().parents[1]/"configs"/"mnist_generator_v1.json"
        config=GeneratorConfig.from_json(str(config_path))
        self.assertEqual(config.canvas_size,36)
        self.assertEqual(config.offset_min,0)
        self.assertEqual(config.offset_max,8)
        self.assertEqual(config.blend_mode,"sum_clip")
        self.assertEqual(config.config_id,"configs/mnist_generator_v1.json")

    def test_split_registry_rejects_source_from_another_split(self):
        registry = {
            "train": ["mnist-train-000100"],
            "val": ["mnist-train-000101"],
            "test": ["mnist-test-000001"],
        }
        with self.assertRaisesRegex(ValueError, "không thuộc split val"):
            generate_synthetic_sample(
                self.sources,
                ["mnist-train-000100"],
                sample_id="leakage-test",
                split="val",
                seed=42,
                split_registry=registry,
            )

    def test_split_registry_accepts_source_from_correct_split(self):
        registry = {
            "train": ["mnist-train-000100"],
            "val": ["mnist-train-000101"],
            "test": ["mnist-test-000001"],
        }
        image, record = generate_synthetic_sample(
            self.sources,
            ["mnist-train-000101"],
            sample_id="valid-val-sample",
            split="val",
            seed=42,
            split_registry=registry,
        )
        self.assertEqual(record["split"], "val")
        self.assertEqual(record["source_ids"], ["mnist-train-000101"])
        self.assertEqual(image.shape, (1, 36, 36))

    def test_split_must_match_original_mnist_partition(self):
        with self.assertRaises(ValueError):
            generate_synthetic_sample(self.sources,["mnist-train-000100"],
                sample_id="wrong-source-split",split="test",seed=1)

    def test_overlap_threshold_edges_and_empty_mask(self):
        first=np.zeros((10,20),dtype=bool)
        first.flat[:100]=True
        second=np.zeros((10,20),dtype=bool)
        second.flat[:15]=True
        second.flat[100:185]=True
        ratio,_,bin_name=_overlap(first,second)
        self.assertEqual(ratio,0.15)
        self.assertEqual(bin_name,"low")
        second.flat[:]=False
        second.flat[:35]=True
        second.flat[100:165]=True
        ratio,_,bin_name=_overlap(first,second)
        self.assertEqual(ratio,0.35)
        self.assertEqual(bin_name,"medium")
        second.flat[:]=False
        second.flat[:36]=True
        second.flat[100:164]=True
        ratio,_,bin_name=_overlap(first,second)
        self.assertGreater(ratio,0.35)
        self.assertEqual(bin_name,"high")
        with self.assertRaises(ValueError):
            _overlap(np.zeros((10,20),dtype=bool),first)

    def test_excluded_manifest_requires_reason(self):
        _,record=generate_synthetic_sample(self.sources,["mnist-train-000100"],
            sample_id="excluded",split="train",seed=5)
        record["label_status"]="excluded"
        with self.assertRaises(ValueError):
            validate_manifest_record(record)
        record["exclusion_reason"]="unreadable source"
        validate_manifest_record(record)

    def test_jsonl_utf8_and_duplicate_sample_id(self):
        _,record=generate_synthetic_sample(self.sources,["mnist-train-000100"],
            sample_id="ảnh-đơn-001",split="train",seed=4)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"manifest.jsonl"
            self.assertEqual(write_manifest_jsonl([record],str(path)),1)
            raw=path.read_text(encoding="utf-8")
            self.assertIn("ảnh-đơn-001",raw)
            self.assertEqual(validate_manifest_record(json.loads(raw)),record)
            with self.assertRaises(ValueError):
                write_manifest_jsonl([record,record],str(path))

if __name__=="__main__":
    unittest.main()
