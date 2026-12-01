"""Kiểm thử pipeline P06-A bằng ảnh và hồ sơ MOCK."""
import csv
import hashlib
from collections import Counter
from contextlib import redirect_stderr
from io import StringIO
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from overlap_digits import real_data
from overlap_digits.real_data import FIELDS, compare, finalize, main, prepare, write_template


class RealDataTests(unittest.TestCase):
    def setUp(self):
        """Dựng data root MOCK cách ly với ảnh, hai nhóm nguồn, nhãn và allocation cố định."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.metadata = self.root / "collection.csv"
        self.allocation = self.root / "allocation.json"
        self.write_json(self.allocation, {"mock-a": "val", "mock-b": "test"})
        self.write_json(self.root / "baseline.json", {})
        self.rows = [
            self.make_sample(index, group, labels, difficulty)
            for index, (group, labels, difficulty) in enumerate(
                [("mock-a", "3", ""), ("mock-a", "8 3", "low"),
                 ("mock-a", "3 3", "high"), ("mock-b", "2", ""),
                 ("mock-b", "0 6", "none"), ("mock-b", "1 1", "medium"),
                 ("mock-a", "", ""), ("mock-b", "", "")], 1)
        ]
        self.rows[-2].update(label_status="pending", reviewer="")
        self.rows[-1].update(label_status="excluded", reviewer="", exclusion_reason="MOCK reason")

    @staticmethod
    def write_json(path, value):
        """Ghi cấu hình hoặc báo cáo MOCK UTF-8 để thay đổi từng trường cần kiểm tra."""
        path.write_text(json.dumps(value), encoding="utf-8")

    def make_sample(self, index, group, labels, difficulty):
        """Tạo ảnh nét tổng hợp và hàng metadata theo index, nhóm, nhãn và độ khó."""
        sid = f"mock-sample-{index:02}"
        image = Image.new("L", (45, 32), 255)
        draw = ImageDraw.Draw(image)
        draw.line((index + 3, 8, 13, 21, 18, 8), fill=0, width=3)
        if len(labels.split()) == 2:
            draw.line((24, 14, 29 + index, 20, 37, 10), fill=70, width=3)
        image.save(self.root / f"{sid}.png")
        return dict(sample_id=sid, image_path=f"{sid}.png", source_id=f"mock-source-{index:02}",
                    source_group=group, method="paint", labels=labels, difficulty=difficulty,
                    reviewer="mock-reviewer", label_status="verified")

    def write_metadata(self):
        """Ghi các hàng fixture đang có bằng đúng header CSV của pipeline."""
        with self.metadata.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)

    def run_prepare(self, prefix="mock", *, check_only=False):
        """Gọi prepare trên fixture, tùy chọn chỉ kiểm tra metadata, rồi trả báo cáo."""
        self.write_metadata()
        options = {} if check_only else dict(
            allocation_path=self.allocation, config_id="baseline.json",
            version="MOCK-v1", prefix=prefix)
        return prepare(self.root, self.metadata, self.root / f"{prefix}.json",
                       mock=True, **options)

    def test_template_and_full_mock_pipeline(self):
        """Kiểm tra template, tạo split và compare hai config trên đúng ba ảnh dev."""
        template = self.root / "template.csv"
        write_template(template)
        self.assertEqual(template.read_text().strip().split(","), list(FIELDS))
        with self.assertRaises(FileExistsError):
            write_template(template)
        check = self.run_prepare("check", check_only=True)
        self.assertEqual(check["label_status"], {"verified": 6, "pending": 1, "excluded": 1})
        self.assertIsNone(check["leakage"])
        report = self.run_prepare()
        for split in ("val", "test"):
            self.assertEqual(report["splits"][split]["label_groups"],
                             {"single": 1, "double_diff": 1, "double_same": 1})
        self.assertEqual(report["leakage"], {"source_id": [], "source_group": [], "sha256": []})
        manifest = self.root / "mock-val.jsonl"
        records = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.assertEqual([row["labels"] for row in records], [[3], [3, 8], [3, 3]])
        self.assertTrue(all(row["overlap_bin"] is None for row in records))
        self.assertTrue(all(row["source_ids"] == [source["source_id"]]
                            for row, source in zip(records, self.rows)))
        candidates = self.root / "candidates.json"
        self.write_json(candidates, {"smaller": {"content_size": 24}})
        result = compare(manifest, self.root / "mock.json", self.root / "visuals",
                         candidates, limit=1, source_ref="abcdef0+worktree")
        self.assertEqual(result["mode"], "MOCK")
        self.assertIsNone(result["selected_config"])
        self.assertEqual(set(result["configs"]), {"baseline", "smaller"})
        self.assertEqual(len(result["montage_sample_ids"]), 3)
        self.assertTrue((self.root / "visuals/montage-smaller.png").is_file())
        self.assertTrue(all(row["shape"] == [1, 36, 36] and row["finite"]
                            and row["deterministic"] for row in result["rows"]))


    def test_compare_refuses_test_manifest_and_reports_changed_image(self):
        """Manifest test bị từ chối và ảnh dev đổi bytes phải được ghi thành lỗi."""
        self.run_prepare()
        report = self.root / "mock.json"
        with self.assertRaisesRegex(ValueError, "real-dev"):
            compare(self.root / "mock-test.jsonl", report, self.root / "invalid",
                    source_ref="abcdef0")
        self.assertFalse((self.root / "invalid").exists())
        (self.root / self.rows[0]["image_path"]).write_bytes(b"MOCK changed")
        result = compare(self.root / "mock-val.jsonl", report, self.root / "changed",
                         source_ref="abcdef0")
        self.assertEqual(result["configs"]["baseline"]["error"], 1)
        self.assertEqual(result["rows"][0]["error"], "hash ảnh đã thay đổi")
        self.assertIn(self.rows[0]["sample_id"], result["montage_sample_ids"])

    def test_source_and_image_leakage_block_manifests(self):
        """Tạo xung đột source hoặc hash để chắc chắn prepare chặn xuất Manifest."""
        self.rows[3]["source_id"] = self.rows[0]["source_id"]
        dev = self.root / self.rows[0]["image_path"]
        test = self.root / self.rows[4]["image_path"]
        test.write_bytes(dev.read_bytes())
        with self.assertRaises(ValueError):
            self.run_prepare()
        report = json.loads((self.root / "mock.json").read_text(encoding="utf-8"))
        self.assertTrue(any("nhiều nhóm người viết" in e for e in report["errors"]))
        self.assertTrue(any("trùng hash" in e for e in report["errors"]))
        self.assertFalse((self.root / "mock-val.jsonl").exists())

    def test_variant_stays_with_original_and_no_overwrite(self):
        """Biến thể phải cùng nguồn và split; chạy lại không được ghi đè file."""
        variant = self.make_sample(9, "mock-a", "3", "")
        variant.update(source_id=self.rows[0]["source_id"], variant="yes")
        self.rows.append(variant)
        self.run_prepare()
        path = self.root / "mock-val.jsonl"
        before = path.read_bytes()
        self.assertEqual(sum(variant["source_id"] in line for line in before.decode().splitlines()), 2)
        with self.assertRaises(FileExistsError):
            self.run_prepare()
        self.assertEqual(path.read_bytes(), before)

    def finalization_fixture(self, version="MOCK-v1"):
        """Chuẩn bị hai config hợp lệ và đường dẫn báo cáo độc lập trên dữ liệu MOCK."""
        self.write_metadata()
        split = self.root / "plan.json"
        prepare(self.root, self.metadata, split, allocation_path=self.allocation,
                config_id="baseline.json", prefix="plan", version=version, mock=True)
        candidates = self.root / "candidates.json"
        self.write_json(candidates, {"smaller": {"content_size": 24}})
        dev = self.root / "dev"
        compare(self.root / "plan-val.jsonl", split, dev, candidates, source_ref="abcdef0")
        comparison = dev / "comparison.json"
        for name in ("baseline", "smaller"):
            (self.root / f"locked-{name}.json").write_bytes(
                (dev / f"config-{name}.json").read_bytes())
        return split, comparison

    def finalization_args(self, paths, prefix="final", config="baseline", root=None):
        """Tạo đối số CLI finalize để kiểm thử filesystem và nhiều tiến trình."""
        split, comparison = paths
        return [
            "finalize", str(root or self.root), str(self.metadata), str(split), str(comparison),
            str(self.root / f"{prefix}.json"), "--prefix", prefix,
            "--comparison-sha256", hashlib.sha256(comparison.read_bytes()).hexdigest(),
            "--config-name", config, "--config-id", f"locked-{config}.json",
        ]

    def adoption_args(self, paths, prefix="final"):
        """Truyền hash báo cáo như quyết định phê duyệt artifact lịch sử."""
        report = self.root / f"{prefix}.json"
        return ["adopt", str(self.root), str(self.metadata), *map(str, paths), str(report),
                "--report-sha256", hashlib.sha256(report.read_bytes()).hexdigest()]

    def expect_cli_failure(self, args, message):
        """Kiểm tra lỗi CLI và lý do từ chối."""
        stderr = StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(main(args), 1)
        self.assertIn(message, stderr.getvalue())

    def test_f03_finalize_immutable_and_verify(self):
        """Kiểm tra khóa theo root/version, đổi đường dẫn, và xác minh hash artifact cuối."""
        paths = self.finalization_fixture()
        self.assertEqual(main(self.finalization_args(paths)), 0)
        for prefix, name in (("second", "baseline"), ("other", "smaller")):
            self.expect_cli_failure(self.finalization_args(paths, prefix, name), "finalized")
            self.assertFalse((self.root / f"{prefix}-val.jsonl").exists())
        alias = self.root / "dev" / ".."
        self.expect_cli_failure(self.finalization_args(paths, "alias", "smaller", alias), "finalized")
        verify = self.adoption_args(paths) + ["--verify-only"]
        self.assertEqual(main(verify), 0)
        for rel, message in (("locked-baseline.json", "config đã chọn"),
                             ("final-test.jsonl", "SHA-256 Manifest cuối"),
                             ("collection.csv", "hash collection"),
                             (".p06-split-MOCK-v1.json", "khóa split"),
                             ("dev/comparison.json", "SHA-256 comparison"),
                             (self.rows[0]["image_path"], "hash ảnh")):
            with self.subTest(artifact=rel):
                path = self.root / rel
                raw = path.read_bytes()
                if rel == ".p06-split-MOCK-v1.json":
                    path.write_text("{}")
                else:
                    path.write_bytes(raw + b"\n")
                try:
                    self.expect_cli_failure(verify, message)
                finally:
                    path.write_bytes(raw)

    def test_f03_adopt_legacy_and_reject_conflicts(self):
        """Mô phỏng artifact lịch sử, xác minh adoption và chặn hai config mâu thuẫn."""
        paths = self.finalization_fixture()
        self.assertEqual(main(self.finalization_args(paths)), 0)
        lock, ready = real_data._finalization_paths(self.root, "MOCK-v1")
        lock.unlink()
        ready.unlink()
        other_report = self.root / "planning-again.json"
        prepare(self.root, self.metadata, other_report, allocation_path=self.allocation,
                config_id="baseline.json", prefix="planning-again", version="MOCK-v1", mock=True)
        self.assertFalse(ready.exists())
        self.expect_cli_failure(self.finalization_args(paths, "bypass", "smaller"), "cần adoption")
        adopt = self.adoption_args(paths)
        wrong = adopt[:-1] + ["0" * 64]
        self.expect_cli_failure(wrong, "SHA-256 báo cáo finalize")
        manifest = self.root / "final-val.jsonl"
        raw = manifest.read_bytes()
        manifest.write_bytes(raw + b"\n")
        self.expect_cli_failure(adopt, "SHA-256 Manifest cuối")
        manifest.write_bytes(raw)
        config = self.root / "locked-baseline.json"
        config_raw = config.read_bytes()
        config.write_bytes(config_raw + b"\n")
        self.expect_cli_failure(adopt, "config đã chọn")
        config.write_bytes(config_raw)
        conflicting = self.root / "other-val.jsonl"
        conflicting.write_bytes(raw.replace(b"locked-baseline.json", b"locked-smaller.json"))
        self.expect_cli_failure(adopt, "mâu thuẫn")
        conflicting.unlink()
        self.assertFalse(lock.exists())
        self.assertEqual(main(adopt), 0)
        self.assertEqual(main(adopt + ["--verify-only"]), 0)
        self.expect_cli_failure(self.finalization_args(paths, "later", "smaller"), "finalized")
        self.assertEqual(manifest.read_bytes(), raw)
        self.assertEqual(config.read_bytes(), config_raw)

    def test_f03_finalize_concurrent_processes(self):
        """Hai tiến trình thật tranh cùng một khóa, chỉ một tiến trình được xuất artifact."""
        paths = self.finalization_fixture()
        env = dict(os.environ, PYTHONUTF8="1")
        # Python nhúng trên Windows bỏ qua PYTHONPATH; truyền đường dẫn của tiến trình cha.
        bootstrap = ("import sys, runpy; "
                     f"sys.path[:0] = {sys.path!r}; "
                     "runpy.run_module('overlap_digits.real_data', run_name='__main__')")
        children = [
            subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-c", bootstrap,
                              *self.finalization_args(paths, prefix, name)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
            for prefix, name in (("first", "baseline"), ("second", "smaller"))
        ]
        outputs = [child.communicate(timeout=60) for child in children]
        self.assertEqual(sorted(child.returncode for child in children), [0, 1], outputs)
        winner = "first" if children[0].returncode == 0 else "second"
        loser = "second" if winner == "first" else "first"
        self.assertEqual(main(self.adoption_args(paths, winner) + ["--verify-only"]), 0)
        self.assertFalse((self.root / f"{loser}-val.jsonl").exists())

    def test_f03_failure_recovery(self):
        """Mô phỏng lỗi I/O tại điểm commit khóa finalize và adoption."""
        paths = self.finalization_fixture()
        lock, ready = real_data._finalization_paths(self.root, "MOCK-v1")
        real_replace = os.replace

        def interrupt_finalize(src, dst):
            """Dừng trước khi khóa pending chuyển sang finalized."""
            if Path(dst) == lock:
                raise OSError("MOCK finalize interrupted")
            real_replace(src, dst)

        with patch.object(real_data.os, "replace", side_effect=interrupt_finalize):
            self.expect_cli_failure(self.finalization_args(paths), "interrupted")
        self.assertEqual(json.loads(lock.read_bytes())["status"], "pending")
        self.expect_cli_failure(self.finalization_args(paths, "other", "smaller"), "pending")
        adopt = self.adoption_args(paths)
        self.expect_cli_failure(adopt + ["--verify-only"], "không khớp khóa")
        self.expect_cli_failure(adopt, "File exists" if os.name != "nt" else "WinError 183")
        # Mô phỏng riêng artifact lịch sử chưa từng có khóa mới.
        lock.unlink()
        ready.unlink()
        real_link = os.link

        def interrupted(src, dst):
            """Chặn đúng hard link xuất khóa adoption sau khi JSON đã được dựng."""
            if Path(dst) == lock:
                raise OSError("MOCK adoption interrupted")
            real_link(src, dst)

        with patch.object(real_data.os, "link", side_effect=interrupted):
            self.expect_cli_failure(adopt, "adoption interrupted")
        self.assertFalse(lock.exists())
        self.assertEqual(main(adopt), 0)

    def test_f03_new_dataset_version(self):
        """Dataset version mới có thể chọn lại config trong cùng data root."""
        paths = self.finalization_fixture("MOCK-v2")
        self.assertEqual(main(self.finalization_args(paths, config="smaller")), 0)
        lock, _ = real_data._finalization_paths(self.root, "MOCK-v2")
        self.assertEqual(json.loads(lock.read_bytes())["selected_config"], "smaller")

    def test_difficulty_validation(self):
        """Kiểm tra độ khó của ảnh đơn, ảnh đôi và các trạng thái chưa xác minh."""
        cases = (
            ("verified", "3", "", True),
            ("verified", "3", "low", False),
            ("verified", "3 8", "none", True),
            ("verified", "3 8", "low", True),
            ("verified", "3 8", "medium", True),
            ("verified", "3 8", "high", True),
            ("verified", "3 8", "", False),
            ("verified", "3 3", "", False),
            ("verified", "3 3", "high", True),
            ("verified", "3 8", "invalid", False),
            ("pending", "3 8", "", True),
            ("pending", "", "", True),
            ("pending", "3 8", "invalid", False),
            ("excluded", "3 3", "", True),
            ("excluded", "", "", True),
        )
        self.rows = [self.rows[0]]
        row = self.rows[0]
        for status, labels, difficulty, valid in cases:
            with self.subTest(status=status, labels=labels, difficulty=difficulty):
                row.update(label_status=status, labels=labels, difficulty=difficulty,
                           exclusion_reason="MOCK" if status == "excluded" else "")
                self.write_metadata()
                samples, issues, _ = real_data._read_metadata(self.metadata, self.root)
                if valid:
                    self.assertEqual(issues, [])
                    self.assertEqual(len(samples), 1)
                else:
                    self.assertEqual(samples, [])
                    self.assertEqual(len(issues), 1)
                    self.assertIn(row["sample_id"], issues[0])
                    self.assertIn("difficulty", issues[0])

    def test_invalid_collection_rows_are_reported(self):
        """Các hàng CSV cố tình sai phải xuất lỗi phù hợp để sửa từng mục."""
        self.rows[0]["reviewer"] = self.rows[0]["source_group"]
        path = self.root / self.rows[1]["image_path"]
        path.write_bytes(b"MOCK corrupt")
        self.rows[2]["labels"] = "8 3 3"
        self.rows[3]["image_path"] = f'../{self.rows[3]["image_path"]}'
        (self.root / self.rows[4]["image_path"]).unlink()
        self.rows[5]["source_group"] = ""
        self.rows[6]["sample_id"] = self.rows[5]["sample_id"]
        self.rows[7]["exclusion_reason"] = ""
        with self.assertRaises(ValueError):
            self.run_prepare("invalid", check_only=True)
        issues = json.loads((self.root / "invalid.json").read_text(encoding="utf-8"))["errors"]
        self.assertEqual(len(issues), 8)
        for text in ("reviewer", "ảnh hỏng", "labels", "tương đối", "ảnh thiếu",
                     "nhóm người viết", "bị trùng", "exclusion_reason"):
            self.assertTrue(any(text in issue for issue in issues), text)

    def test_p2_split_lock_rejects_reallocation_and_tampered_inputs(self):
        """P2-01 chặn đổi allocation hoặc chỉnh Manifest dù báo cáo đã cập nhật hash."""
        initial = self.run_prepare()
        manifest = self.root / "mock-val.jsonl"
        report = self.root / "mock.json"
        original_metadata = self.metadata.read_bytes()
        self.assertEqual(initial["splits"]["val"]["sha256"],
                         self.run_prepare("same-split")["splits"]["val"]["sha256"])
        compare(manifest, report, self.root / "compare", source_ref="abcdef0")
        self.write_json(self.allocation, {"mock-a": "test", "mock-b": "val"})
        with self.assertRaisesRegex(ValueError, "khóa split"):
            self.run_prepare("swapped")
        self.assertFalse((self.root / "swapped-test.jsonl").exists())
        self.assertEqual(self.metadata.read_bytes(), original_metadata)

        # Sửa cả Manifest và hash báo cáo vẫn không khớp lock gốc.
        raw = manifest.read_bytes()
        manifest.write_bytes(raw + b"\n")
        initial["splits"]["val"]["sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        self.write_json(report, initial)
        with self.assertRaisesRegex(ValueError, "khóa split"):
            compare(manifest, report, self.root / "tampered", source_ref="abcdef0")
        self.assertFalse((self.root / "tampered").exists())

    def test_p2_finalize_binds_comparison_split_and_selected_config(self):
        """P2-01 ràng buộc comparison với khóa, config, CSV và Manifest đã pin."""
        initial = self.run_prepare()
        manifest = self.root / "mock-val.jsonl"
        split = self.root / "mock.json"
        output = self.root / "compare"
        compare(manifest, split, output, source_ref="abcdef0")
        comparison = output / "comparison.json"
        raw = comparison.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        config_id = "chosen.json"
        original = self.metadata.read_bytes()
        (self.root / config_id).write_bytes((output / "config-baseline.json").read_bytes())

        def finish(expected=digest):
            """Gọi finalize MOCK với SHA-256 được truyền để thử cả hồ sơ đúng và sai."""
            return finalize(self.root, self.metadata, split, comparison, self.root / "final.json",
                            comparison_sha256=expected, config_name="baseline",
                            config_id=config_id, prefix="final")

        wrong = json.loads(raw)
        for key in ("dataset_version", "split_lock_sha256", "split_report_sha256", "manifest_sha256"):
            with self.subTest(key=key):
                self.write_json(comparison, dict(wrong, **{key: "different"}))
                with self.assertRaisesRegex(ValueError, "SHA-256 comparison"):
                    finish()
                with self.assertRaisesRegex(ValueError, "provenance comparison"):
                    finish(hashlib.sha256(comparison.read_bytes()).hexdigest())
        comparison.write_bytes(raw)
        self.write_json(self.root / config_id, {"content_size": 24})
        with self.assertRaisesRegex(ValueError, "config đã chọn"):
            finish()
        (self.root / config_id).write_bytes((output / "config-baseline.json").read_bytes())
        self.metadata.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "hash collection"):
            finish()
        self.metadata.write_bytes(original)
        test_manifest = self.root / "mock-test.jsonl"
        test_raw = test_manifest.read_bytes()
        test_manifest.write_bytes(test_raw + b"\n")
        with self.assertRaisesRegex(ValueError, "Manifest test"):
            finish()
        test_manifest.write_bytes(test_raw)

        final = finish()
        self.assertEqual(final["dataset_version"], initial["dataset_version"])
        self.assertEqual(final["coverage"], {"ok": 3})
        for name in ("val", "test"):
            planned = (self.root / f"mock-{name}.jsonl").read_text().splitlines()
            published = (self.root / f"final-{name}.jsonl").read_text().splitlines()
            self.assertEqual([dict(json.loads(row), config_id=config_id) for row in planned],
                             [json.loads(row) for row in published])
        with self.assertRaises(FileExistsError):
            finish()
        self.assertEqual(self.metadata.read_bytes(), original)
        self.assertEqual(test_manifest.read_bytes(), test_raw)

    def test_p2_compare_coverage_with_config_and_image_errors(self):
        """P2-02 đảm bảo mọi cặp mẫu/config có một kết quả ngay cả khi gặp OSError."""
        self.run_prepare()
        root = self.root
        candidates = root / "candidates.json"
        self.write_json(candidates, {"smaller": {"content_size": 24}, "smallest": {"content_size": 20}})
        original = self.metadata.read_bytes()
        val_ids = {row["sample_id"] for row in self.rows[:3]}
        expected = {(sid, name) for sid in val_ids for name in ("baseline", "smaller", "smallest")}
        preprocess = real_data.preprocess_image
        for failed in ({28}, {24}, {20}, {28, 24, 20}):
            with self.subTest(failed=failed):
                def preprocess_or_error(image, config):
                    """Giả lập lỗi xử lý theo kích thước config, các config khác chạy hàm thật."""
                    if config.content_size in failed:
                        raise OSError("MOCK config error")
                    return preprocess(image, config)

                with patch.object(real_data, "preprocess_image", side_effect=preprocess_or_error):
                    result = compare(root / "mock-val.jsonl", root / "mock.json",
                                     root / f"compare-{min(failed)}-{len(failed)}",
                                     candidates, source_ref="abcdef0")
                actual = Counter((row["sample_id"], row["config"]) for row in result["rows"])
                self.assertEqual(actual, {pair: 1 for pair in expected})
                for name, size in (("baseline", 28), ("smaller", 24), ("smallest", 20)):
                    config = result["configs"][name]
                    self.assertEqual((config["ok"], config["error"]),
                                     (0, 3) if size in failed else (3, 0))

        original_relative = real_data._relative_file
        missing = self.rows[0]["image_path"]
        def unreadable(root, name):
            """Giả lập lỗi đọc một file và giữ resolver thật cho các file còn lại."""
            if name == missing:
                raise OSError("MOCK read error")
            return original_relative(root, name)
        with patch.object(real_data, "_relative_file", side_effect=unreadable):
            result = compare(root / "mock-val.jsonl", root / "mock.json", root / "io-error",
                             candidates, source_ref="abcdef0")
        self.assertEqual(Counter((row["sample_id"], row["config"]) for row in result["rows"]),
                         {pair: 1 for pair in expected})
        self.assertEqual({(v["ok"], v["error"]) for v in result["configs"].values()}, {(2, 1)})
        self.assertEqual(self.metadata.read_bytes(), original)

    def test_unassigned_verified_source_returns_failure_via_cli(self):
        """CLI phải báo mã lỗi khi một nhóm ảnh verified chưa được cấp split."""
        self.write_metadata()
        self.write_json(self.allocation, {"mock-a": "val"})
        out = self.root / "bad-allocation.json"
        with redirect_stderr(StringIO()) as err:
            code = main(["prepare", str(self.root), str(self.metadata), str(out), "--mock",
                         "--allocation", str(self.allocation), "--config", "baseline.json",
                         "--version", "MOCK-v1", "--prefix", "mock"])
        self.assertEqual(code, 1)
        self.assertIn("kiểm tra thất bại", err.getvalue())
        self.assertIn("chưa được chỉ định", out.read_text(encoding="utf-8"))
