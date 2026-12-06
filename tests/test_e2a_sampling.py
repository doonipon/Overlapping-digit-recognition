import copy
import hashlib
import json
import unittest
from pathlib import Path
import tempfile
import zipfile

import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from overlap_digits.labels import encode_labels
from experiments.e2a.sampling import (
    GROUPS,
    expected_draw_distribution,
    make_sampler,
    sample_weights,
    summarize_rows,
    validate_mix,
)
from experiments.e2a.train import (
    effective_e2_config,
    effective_e2_config_sha256,
    fresh_kaggle_api_download,
    file_sha256,
    load_e2_config,
    loader_for_phase,
    validate_experiment_config,
)
from experiments.e1.kaggle_training import (
    create_snapshot,
    download_latest_snapshot,
    inspect_checkpoint_sink_for_new_run,
    probe_checkpoint_sink,
    publish_snapshot_round_trip,
    restore_snapshot,
)
from overlap_digits.training.checkpoint import create_checkpoint, save_epoch_checkpoints

MIX = {"single": 0.4, "double_same": 0.2, "double_diff": 0.4}


def row(labels, overlap=None, sample_id="x"):
    return {"sample_id": sample_id, "labels": labels, "class_id": encode_labels(labels), "overlap_bin": overlap}


def fixture_rows():
    return [
        row([0], sample_id="s0"), row([1], sample_id="s1"), row([2], sample_id="s2"), row([3], sample_id="s3"),
        row([0, 0], "none", "r0"), row([1, 1], "low", "r1"), row([2, 2], "medium", "r2"), row([3, 3], "high", "r3"),
        row([0, 1], "none", "d0"), row([0, 2], "low", "d1"), row([0, 3], "medium", "d2"), row([0, 4], "high", "d3"),
    ]


class E2AWeightedSamplerTests(unittest.TestCase):
    def test_config_pins_e1_contract_and_sampling_only(self):
        path = Path(__file__).parents[1] / "experiments" / "e2a" / "config.json"
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        self.assertEqual(config["schema"], "e2a-weighted-sampling-v1")
        self.assertEqual(config["target_group_probabilities"], MIX)
        self.assertEqual(config["num_samples_per_epoch"], 120000)
        self.assertTrue(config["replacement"])
        self.assertEqual(config["training_config_overrides"], {})
        base = json.loads((path.parents[1] / "e1" / "config.json").read_text(encoding="utf-8-sig"))
        canonical = json.dumps(base, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(), config["base_e1_config_sha256"])
        self.assertEqual(base["model_seed"], 42)
        self.assertEqual(base["batch_size"], 8)
        self.assertEqual(base["optimizer"], "Adam")
        self.assertEqual(base["lr"], 0.001)
        self.assertEqual(config["expected_overlap_counts_by_group"], {
            "double_same": {"none": 5000, "low": 5000, "medium": 5000, "high": 5000},
            "double_diff": {"none": 22500, "low": 22500, "medium": 22500, "high": 22500},
        })
        self.assertEqual(config["expected_draws_per_class"], {
            "single_class": 4800.0,
            "repeated_pair_class": 2400.0,
            "different_pair_class": 1066.6666666666667,
        })
        self.assertEqual(config["sampler_seed_rule"], base["sampler_seed_rule"] if "sampler_seed_rule" in base else
                         "reuse E1 model_seed=42; deterministic epoch generator initialized by E1 seed_epoch_sampler(seed, epoch)")
        raw_sha = file_sha256(path)
        loaded, verified_sha = load_e2_config(path, raw_sha)
        self.assertEqual(loaded, config)
        self.assertEqual(verified_sha, raw_sha)
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            load_e2_config(path, "0" * 64)
        changed = copy.deepcopy(config)
        changed["num_samples_per_epoch"] = 119999
        with tempfile.TemporaryDirectory() as tmp:
            altered = Path(tmp) / "config.json"
            altered.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "epoch draw count"):
                load_e2_config(altered, file_sha256(altered))

    def test_group_weights_sum_to_requested_probabilities(self):
        rows = fixture_rows()
        before = copy.deepcopy(rows)
        weights = sample_weights(rows, MIX)
        summary = summarize_rows(rows)
        sums = {g: float(sum(weights[i] for i, r in enumerate(rows)
                             if ("single" if len(r["labels"]) == 1 else
                                 "double_same" if r["labels"][0] == r["labels"][1] else "double_diff") == g))
                for g in GROUPS}
        self.assertEqual(sums, MIX)
        self.assertEqual(summary["row_count"], 12)
        self.assertEqual(rows, before)

    def test_expected_class_and_overlap_distribution(self):
        rows = fixture_rows()
        expected = expected_draw_distribution(rows, MIX, num_samples=12000)
        self.assertEqual(expected["group_draws"], {"single": 4800.0, "double_same": 2400.0, "double_diff": 4800.0})
        self.assertEqual(expected["overlap_draws"], {"none": 1800.0, "low": 1800.0, "medium": 1800.0, "high": 1800.0})
        self.assertEqual(expected["overlap_draws_by_group"], {
            "single": {},
            "double_same": {"none": 600.0, "low": 600.0, "medium": 600.0, "high": 600.0},
            "double_diff": {"none": 1200.0, "low": 1200.0, "medium": 1200.0, "high": 1200.0},
        })
        self.assertTrue(all(0 <= value <= population for value, population in zip(
            expected["expected_unique_rows_by_group"].values(), [4, 4, 4])))
        self.assertTrue(all(value >= 0 for value in expected["expected_repeat_draws_by_group"].values()))
        # Each fixture row within a group is equiprobable, so class expectations follow group/class population.
        self.assertEqual(expected["class_draws"][str(encode_labels([0]))], 1200.0)
        self.assertEqual(expected["class_draws"][str(encode_labels([0, 0]))], 600.0)

    def test_sampler_uses_replacement_and_exact_epoch_length(self):
        rows = fixture_rows()
        sampler = make_sampler(rows, MIX, 120, generator=torch.Generator().manual_seed(42))
        draws = list(sampler)
        self.assertEqual(len(draws), 120)
        self.assertTrue(sampler.replacement)
        self.assertEqual(sampler.last_draw_counts["status"], "complete")
        self.assertEqual(sampler.last_draw_counts["drawn"], 120)
        self.assertEqual(sum(sampler.last_draw_counts["group_counts"].values()), 120)
        self.assertLess(len(set(draws)), len(draws))

    def test_sampler_is_reproducible_for_same_seed(self):
        rows = fixture_rows()
        a = list(make_sampler(rows, MIX, 500, generator=torch.Generator().manual_seed(4243)))
        b = list(make_sampler(rows, MIX, 500, generator=torch.Generator().manual_seed(4243)))
        self.assertEqual(a, b)

    def test_empirical_group_mix_tracks_expectation(self):
        rows = fixture_rows()
        sampler = make_sampler(rows, MIX, 60000, generator=torch.Generator().manual_seed(4250))
        list(sampler)
        actual = sampler.last_draw_counts["group_counts"]
        self.assertEqual(sum(actual.values()), 60000)
        self.assertLessEqual(abs(actual["single"] / 60000 - 0.4), 0.012)
        self.assertLessEqual(abs(actual["double_same"] / 60000 - 0.2), 0.012)
        self.assertLessEqual(abs(actual["double_diff"] / 60000 - 0.4), 0.012)
        classes = sampler.last_draw_counts["class_counts"]
        for class_id in (encode_labels([0]), encode_labels([1]), encode_labels([2]), encode_labels([3])):
            self.assertLessEqual(abs(classes[str(class_id)] - 6000), 360)
        for class_id in (encode_labels([0, 0]), encode_labels([1, 1]), encode_labels([2, 2]), encode_labels([3, 3])):
            self.assertLessEqual(abs(classes[str(class_id)] - 3000), 240)
        for class_id in (encode_labels([0, 1]), encode_labels([0, 2]), encode_labels([0, 3]), encode_labels([0, 4])):
            self.assertLessEqual(abs(classes[str(class_id)] - 6000), 360)
        for overlap_count in sampler.last_draw_counts["overlap_counts"].values():
            self.assertLessEqual(abs(overlap_count - 9000), 450)

    def test_invalid_rows_and_mix_fail_closed(self):
        with self.assertRaises(ValueError): validate_mix({"single": 0.4, "double_same": 0.2, "double_diff": 0.3})
        with self.assertRaises(ValueError): validate_mix({"single": True, "double_same": 0.2, "double_diff": 0.4})
        bad_label = [row([0], sample_id="s")]; bad_label[0]["class_id"] = 1
        with self.assertRaises(ValueError): sample_weights(bad_label, MIX)
        bad_bin = fixture_rows(); bad_bin[-1]["overlap_bin"] = "unknown"
        with self.assertRaises(ValueError): sample_weights(bad_bin, MIX)

    def test_training_loader_is_weighted_and_validation_is_unchanged(self):
        rows = fixture_rows()

        class FixtureDataset(Dataset):
            def __init__(self, values): self.rows = values
            def __len__(self): return len(self.rows)
            def __getitem__(self, index): return index

        class Core:
            @staticmethod
            def default_loader_workers(): return 0
            @staticmethod
            def seed_epoch_sampler(generator, seed, epoch):
                generator.manual_seed(seed + epoch)
                return generator

        data = FixtureDataset(rows)
        cfg = {"e2a_sampling": {"target_group_probabilities": MIX,
                                "num_samples_per_epoch": 120000},
               "batch_size": 8, "model_seed": 42}
        remembered = []
        train_loader = loader_for_phase(Core, lambda *a, **k: self.fail("training delegated"),
                                        data, cfg, epoch=3, shuffle=True,
                                        num_workers=0, sampler_callback=remembered.append)
        self.assertIsInstance(train_loader.sampler, WeightedRandomSampler)
        self.assertEqual(len(train_loader), 15000)
        self.assertIs(train_loader.sampler, remembered[0])

        sentinel = object()
        calls = []
        def original(*args, **kwargs):
            calls.append((args, kwargs))
            return sentinel
        result = loader_for_phase(Core, original, data, cfg, epoch=4, shuffle=False,
                                  num_workers=0)
        self.assertIs(result, sentinel)
        self.assertEqual(calls[0][0], (data, cfg))
        self.assertEqual(calls[0][1], {"epoch": 4, "shuffle": False, "num_workers": 0})

    def test_effective_checkpoint_config_binds_e2_config_and_source(self):
        base = {"model_seed": 42, "batch_size": 8, "optimizer": "Adam", "lr": 0.001}
        e2 = {"schema": "e2a-weighted-sampling-v1", "target_group_probabilities": MIX,
              "num_samples_per_epoch": 120000, "sampler_seed_rule": "seed(epoch)"}
        before = copy.deepcopy(base)
        effective = effective_e2_config(base, e2, "a" * 64, "b" * 64)
        self.assertEqual(base, before)
        self.assertEqual({k: effective[k] for k in base}, base)
        first = effective_e2_config_sha256(base, e2, "a" * 64, "b" * 64)
        self.assertNotEqual(first, effective_e2_config_sha256(base, e2, "c" * 64, "b" * 64))
        self.assertNotEqual(first, effective_e2_config_sha256(base, e2, "a" * 64, "c" * 64))

    def test_all_e2_ablation_configs_are_pinned_and_change_only_declared_fields(self):
        root = Path(__file__).parents[1] / "experiments/e2a"
        for experiment in ("e2-b", "e2-c", "e2-d", "e2-e"):
            path = root / "variants" / f"{experiment}.json"
            config, _ = load_e2_config(path, file_sha256(path))
            self.assertIs(validate_experiment_config(config), config)
            self.assertEqual(config["augmentation"], {"enabled": False})
            self.assertEqual(config["num_samples_per_epoch"], 120000)
            self.assertEqual(config["optimizer"], "Adam")
            self.assertEqual(config["weight_decay"], 1e-5)
            self.assertEqual(config["batch_size"], 8)
        b = json.loads((root / "variants/e2-b.json").read_text(encoding="utf-8"))
        c = json.loads((root / "variants/e2-c.json").read_text(encoding="utf-8"))
        self.assertEqual(b["training_config_overrides"], {"lr": 0.0005, "scheduler": "plateau"})
        self.assertEqual(c["training_config_overrides"], {"epochs": 30, "early_stopping_patience": 7})

    def test_combined_group_class_and_overlap_margins_are_exact_and_reproducible(self):
        rows = []
        for labels in ([0], [1], [0, 0], [1, 1], [0, 1], [0, 2]):
            if len(labels) == 1:
                rows.append(row(list(labels), sample_id=f"s{labels[0]}"))
            else:
                for overlap in ("none", "low", "medium", "high"):
                    rows.append(row(list(labels), overlap, f"{labels}-{overlap}"))
        targets = {group: {"none": 0.2, "low": 0.2, "medium": 0.25, "high": 0.35}
                   for group in ("double_same", "double_diff")}
        mix = {"single": 0.4, "double_same": 0.2, "double_diff": 0.4}
        weights = sample_weights(rows, mix, targets)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
        for group, expected in mix.items():
            group_indices = [i for i, item in enumerate(rows)
                             if ("single" if len(item["labels"]) == 1 else
                                 "double_same" if item["labels"][0] == item["labels"][1] else "double_diff") == group]
            self.assertAlmostEqual(float(weights[group_indices].sum()), expected, places=12)
            class_mass = {}
            overlap_mass = {}
            for index in group_indices:
                item = rows[index]
                class_mass[item["class_id"]] = class_mass.get(item["class_id"], 0.0) + float(weights[index])
                if item["overlap_bin"] is not None:
                    overlap_mass[item["overlap_bin"]] = overlap_mass.get(item["overlap_bin"], 0.0) + float(weights[index])
            self.assertLess(max(class_mass.values()) - min(class_mass.values()), 1e-10)
            if group != "single":
                for overlap, probability in targets[group].items():
                    self.assertAlmostEqual(overlap_mass[overlap] / expected, probability, places=10)
        first = list(make_sampler(rows, mix, 500, generator=torch.Generator().manual_seed(42), overlap_targets=targets))
        second = list(make_sampler(rows, mix, 500, generator=torch.Generator().manual_seed(42), overlap_targets=targets))
        self.assertEqual(first, second)

    def test_kaggle_api_download_uses_fresh_target_for_inspect_probe_publish_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            remote = {"README.md": b"private E2-A sink"}

            class KaggleApiFixture:
                def __init__(self):
                    self.calls = []

                def dataset_download_files(self, handle, *, path, force, quiet, unzip):
                    self.calls.append((handle, path, force, quiet, unzip))
                    destination = Path(path)
                    with zipfile.ZipFile(destination / "download.zip", "w") as archive:
                        for name, payload in remote.items():
                            archive.writestr(name, payload)

            api = KaggleApiFixture()

            def download(handle, output_dir):
                return fresh_kaggle_api_download(api, handle, output_dir)

            state = {"metadata": {"isPrivate": True}, "status": "ready"}
            inspect = inspect_checkpoint_sink_for_new_run(
                handle="owner/e2a-private-sink", run_id="e2a-test-run",
                download=download, state_info=lambda _handle: state,
                scratch_root=root / "inspect", attempts=1,
            )
            self.assertEqual(inspect["status"], "PASS")
            self.assertFalse(inspect["existing_probe"])

            uploads = []

            def upload(handle, folder):
                uploads.append(handle)
                remote.clear()
                remote.update({p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()})

            probe = probe_checkpoint_sink(
                handle="owner/e2a-private-sink", run_id="e2a-test-run",
                upload=upload, download=download, state_info=lambda _handle: state,
                scratch_root=root / "probe", attempts=2, sleep_fn=lambda _seconds: None,
            )
            self.assertEqual(probe["status"], "PASS")
            self.assertEqual(probe["run_id"], "e2a-test-run")
            self.assertEqual(uploads, ["owner/e2a-private-sink"])
            self.assertTrue(all(force and quiet and not unzip for _, _, force, quiet, unzip in api.calls))
            self.assertTrue(all(Path(output).name.startswith("fresh-") for _, output, *_ in api.calls))
            self.assertEqual(len({output for _, output, *_ in api.calls}), len(api.calls))
            self.assertTrue(all(Path(output).is_absolute() for _, output, *_ in api.calls))

            run_dir = root / "run"
            model = torch.nn.Linear(2, 2)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            optimizer.zero_grad()
            model(torch.ones((1, 2))).sum().backward()
            optimizer.step()
            checkpoint = create_checkpoint(
                model=model, optimizer=optimizer, epoch=1, seed=42,
                best_val_all_label_accuracy=0.5, run_id="e2a-test-run",
                code_commit="74b8c224cbfb15197ee2cd04374e31bd4368a51a",
                config={"lr": 0.001}, preprocessing={"mode": "fixed"},
                input_size=[1, 36, 36], dataset_version="E2-A-test",
                manifest_hash="a" * 64,
                class_mapping_version="74b8c224cbfb15197ee2cd04374e31bd4368a51a",
            )
            checkpoint.update(
                best_epoch=1,
                history=[{"epoch": 1, "train": {"loss": 1.0},
                          "validation": {"all_label_accuracy": 0.5}, "is_best": True}],
                e1_state={"config_hash": "b" * 64, "source_tree_sha256": "c" * 64,
                          "scheduler": None, "bad_epochs": 0},
            )
            save_epoch_checkpoints(checkpoint, run_dir, is_best=True)
            for name, value in {
                "history.json": checkpoint["history"],
                "benchmark.json": {"test_fixture": True},
                "best_validation.json": {"epoch": 1, "all_label_accuracy": 0.5},
            }.items():
                (run_dir / name).write_text(json.dumps(value), encoding="utf-8")
            snapshot = root / "snapshot"
            receipt = create_snapshot(run_dir, snapshot)

            round_trip = publish_snapshot_round_trip(
                handle="owner/e2a-private-sink", snapshot_dir=snapshot,
                expected_receipt=receipt, upload=upload, download=download,
                state_info=lambda _handle: state, scratch_root=root / "publish",
                attempts=1, sleep_fn=lambda _seconds: None,
            )
            self.assertEqual(round_trip["run_id"], "e2a-test-run")
            resume_snapshot = root / "resume-snapshot"
            resume_receipt = download_latest_snapshot(
                handle="owner/e2a-private-sink", download=download,
                state_info=lambda _handle: state, destination=resume_snapshot,
                scratch_root=root / "resume", attempts=1,
            )
            self.assertEqual(resume_receipt["files"], receipt["files"])
            restored = root / "restored"
            restore_snapshot(resume_snapshot, restored)
            self.assertEqual((restored / "last.pt").read_bytes(), (run_dir / "last.pt").read_bytes())
            self.assertEqual(len(api.calls), 4)

    def test_kaggle_api_download_fails_closed_on_empty_or_linked_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            class EmptyApi:
                def dataset_download_files(self, handle, *, path, force, quiet, unzip):
                    return None

            with self.assertRaisesRegex(ValueError, "exactly one fresh Dataset ZIP"):
                fresh_kaggle_api_download(EmptyApi(), "owner/private", root / "empty")

            class IgnoringPathApi:
                def dataset_download_files(self, handle, *, path, force, quiet, unzip):
                    # Simulate a client ignoring the explicit destination and
                    # writing elsewhere instead of into this poll's fresh folder.
                    outside = root / "outside"
                    outside.mkdir()
                    (outside / "real.txt").write_text("payload", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "exactly one fresh Dataset ZIP"):
                fresh_kaggle_api_download(IgnoringPathApi(), "owner/private", root / "linked")

    def test_fresh_kaggle_api_download_rejects_zip_slip_duplicate_and_crc(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for label, members, corrupt in (
                ("traversal", [("../escaped.txt", b"x")], False),
                ("duplicate", [("README.txt", b"a"), ("README.txt", b"b")], False),
                ("crc", [("README.txt", b"payload")], True),
            ):
                class MalformedZipApi:
                    def dataset_download_files(self, dataset, *, path, force, quiet, unzip):
                        zpath = Path(path) / "payload.zip"
                        with zipfile.ZipFile(zpath, "w") as archive:
                            for name, payload in members:
                                archive.writestr(name, payload)
                        if corrupt:
                            with zipfile.ZipFile(zpath, "r") as archive:
                                info = archive.infolist()[0]
                                offset = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
                            raw = bytearray(zpath.read_bytes()); raw[offset + 1] ^= 0x01; zpath.write_bytes(raw)

                target = root / label
                with self.assertRaises(ValueError):
                    fresh_kaggle_api_download(MalformedZipApi(), "owner/private", target)
                self.assertEqual(list(target.glob("extracted/*")), [])


if __name__ == "__main__":
    unittest.main()
