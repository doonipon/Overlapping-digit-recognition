"""Regression tests for P02 dataset-wide audit, config portability and atomic writes."""
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from overlap_digits.data import (audit_dataset, audit_manifests, assert_split_stability,
    resolve_config_path, verify_reconstruction, write_dataset_artifacts)
from overlap_digits.data.generator import generate_synthetic_sample

class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.lookup={
            "mnist-train-000100":(np.pad(np.ones((18,11),dtype=np.float32),((5,5),(8,9))),3),
            "mnist-train-000101":(np.pad(np.ones((18,11),dtype=np.float32)*.8,((5,5),(8,9))),3),
            "mnist-test-000001":(np.pad(np.ones((18,11),dtype=np.float32),((5,5),(8,9))),8),
        }
        self.train_img,self.train=generate_synthetic_sample(self.lookup,["mnist-train-000100"],sample_id="train-1",split="train",seed=7)
        self.val_img,self.val=generate_synthetic_sample(self.lookup,["mnist-train-000101"],sample_id="val-1",split="val",seed=8)
        self.test_img,self.test=generate_synthetic_sample(self.lookup,["mnist-test-000001"],sample_id="test-1",split="test",seed=9)
    def test_audit_counts_all_splits_and_65_classes(self):
        report=audit_dataset([self.train,self.val,self.test])
        self.assertEqual(report["total_samples"],3)
        self.assertEqual(report["split_counts"],{"train":1,"val":1,"test":1})
        self.assertEqual(len(report["class_counts_65"]["train"]),65)
    def test_audit_detects_source_leakage(self):
        bad=dict(self.val); bad["source_ids"]=["mnist-train-000100"]
        with self.assertRaisesRegex(ValueError,"source leakage"):
            audit_dataset([self.train,bad,self.test])
    def test_audit_detects_source_group_leakage(self):
        a=dict(self.train); b=dict(self.val); a["domain"]="real"; b["domain"]="real"
        for row in (a,b):
            row.update(source_ids=[row["sample_id"]],source_group="same-writer",seed=None,offsets=None,
                       blend_mode=None,overlap_ratio=None,overlap_bin=None,overlap_pixels=None,
                       image_path="images/"+row["sample_id"]+".png")
        with self.assertRaisesRegex(ValueError,"source_group leakage"):
            audit_dataset([a,b])
    def test_config_is_bundled_and_resolved_after_move(self):
        config={"config_version":"1","dataset_version":"p02-mnist-v1","canvas_size":36,
                "source_image_size":28,"offset_min":0,"offset_max":8,"pixel_min":0.0,
                "pixel_max":1.0,"mask_threshold":0.1,"blend_mode":"sum_clip",
                "config_id":"configs/mnist_generator_v1.json"}
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); source=root/"source.json"; source.write_text(json.dumps(config),encoding="utf-8")
            out=root/"moved-dataset"
            report=write_dataset_artifacts([self.train,self.val,self.test],out,source)
            moved=root/"moved-again"; import shutil; shutil.move(out,moved)
            resolved=resolve_config_path(self.train["config_id"],moved)
            self.assertTrue(resolved.is_file())
            result=verify_reconstruction(self.lookup,self.train,self.train_img,moved)
            self.assertTrue(result["matches"])
            self.assertEqual(len(report["manifest_sha256"]),64)

    def test_audit_multiple_manifests_detects_cross_manifest_leakage(self):
        bad = dict(self.val)
        bad["source_ids"] = ["mnist-train-000100"]
        with self.assertRaisesRegex(ValueError, "source leakage"):
            audit_manifests({"train": [self.train], "val": [bad], "test": [self.test]})

    def test_audit_rejects_mixed_dataset_versions_and_duplicate_ids(self):
        bad_version = dict(self.val)
        bad_version["dataset_version"] = "another-version"
        with self.assertRaisesRegex(ValueError, "dataset_version"):
            audit_dataset([self.train, bad_version])
        duplicate = dict(self.val)
        duplicate["sample_id"] = self.train["sample_id"]
        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            audit_dataset([self.train, duplicate])

    def test_val_test_split_fingerprints_detect_changes(self):
        report = audit_dataset([self.train, self.val, self.test])
        fingerprints = report["split_manifest_sha256"]
        self.assertEqual(assert_split_stability([self.train, self.val, self.test], fingerprints), fingerprints)
        changed = dict(self.val)
        changed["seed"] += 1
        with self.assertRaisesRegex(ValueError, "val manifest changed"):
            assert_split_stability([self.train, changed, self.test], fingerprints)

    def test_reconstruction_rejects_source_outside_split_registry(self):
        with tempfile.TemporaryDirectory() as td:
            config = {"config_version":"1","dataset_version":"p02-mnist-v1","canvas_size":36,
                "source_image_size":28,"offset_min":0,"offset_max":8,"pixel_min":0.0,
                "pixel_max":1.0,"mask_threshold":0.1,"blend_mode":"sum_clip",
                "config_id":"configs/mnist_generator_v1.json"}
            source = Path(td) / "source.json"
            source.write_text(json.dumps(config), encoding="utf-8")
            write_dataset_artifacts([self.train], Path(td) / "bundle", source)
            with self.assertRaisesRegex(ValueError, "not members of split"):
                verify_reconstruction(self.lookup, self.train, self.train_img,
                    Path(td) / "bundle", split_registry={"train": [], "val": [], "test": []})

    def test_config_path_is_relative_to_manifest_directory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            config = {"config_version":"1","dataset_version":"p02-mnist-v1","canvas_size":36,
                "source_image_size":28,"offset_min":0,"offset_max":8,"pixel_min":0.0,
                "pixel_max":1.0,"mask_threshold":0.1,"blend_mode":"sum_clip",
                "config_id":"configs/mnist_generator_v1.json"}
            source = root / "source.json"
            source.write_text(json.dumps(config), encoding="utf-8")
            output = root / "bundle"
            write_dataset_artifacts([self.train], output, source, manifest_name="manifests/train.jsonl")
            manifest = output / "manifests" / "train.jsonl"
            resolved = resolve_config_path(self.train["config_id"], manifest_path=manifest)
            self.assertTrue(resolved.is_file())
            self.assertEqual(resolved, (output / "manifests" / "configs" / "mnist_generator_v1.json").resolve())


    def test_export_refuses_to_overwrite_immutable_config(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            config = {"config_version":"1","dataset_version":"p02-mnist-v1","canvas_size":36,
                "source_image_size":28,"offset_min":0,"offset_max":8,"pixel_min":0.0,
                "pixel_max":1.0,"mask_threshold":0.1,"blend_mode":"sum_clip",
                "config_id":"configs/mnist_generator_v1.json"}
            source = root / "source.json"
            source.write_text(json.dumps(config), encoding="utf-8")
            output = root / "bundle"
            write_dataset_artifacts([self.train], output, source)
            bundled = output / config["config_id"]
            bundled.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "immutable dataset config"):
                write_dataset_artifacts([self.train], output, source)

    def test_export_rejects_manifest_path_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            config = {"config_version":"1","dataset_version":"p02-mnist-v1","canvas_size":36,
                "source_image_size":28,"offset_min":0,"offset_max":8,"pixel_min":0.0,
                "pixel_max":1.0,"mask_threshold":0.1,"blend_mode":"sum_clip",
                "config_id":"configs/mnist_generator_v1.json"}
            source = root / "source.json"
            source.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest_name"):
                write_dataset_artifacts([self.train], root / "bundle", source,
                                        manifest_name="../outside.jsonl")

    def test_manifest_write_is_atomic_on_invalid_row(self):
        with tempfile.TemporaryDirectory() as td:
            from overlap_digits.data.manifest import write_manifest_jsonl
            path=Path(td)/"manifest.jsonl"; path.write_text("previous-good-file",encoding="utf-8")
            bad=dict(self.train); bad["label_status"]="invalid"
            with self.assertRaises(ValueError): write_manifest_jsonl([self.train,bad],str(path))
            self.assertEqual(path.read_text(encoding="utf-8"),"previous-good-file")

if __name__=="__main__": unittest.main()
