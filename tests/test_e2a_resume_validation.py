from copy import deepcopy
import unittest

import torch

from experiments.e2a.resume_validation import validate_resume_state


def epoch22_fixture():
    history = [
        {"epoch": epoch, "train": {"sample_count": 120000}, "validation": {"all_label_accuracy": 0.55},
         "is_best": epoch == 22, "learning_rate": 0.000125}
        for epoch in range(1, 23)
    ]
    return {
        "epoch": 22, "best_epoch": 22, "best_val_all_label_accuracy": 0.55, "history": history,
        "config": {"batch_size": 8, "scheduler": "plateau", "e2_experiment": {"num_samples_per_epoch": 120000}},
        "optimizer_state": {
            "param_groups": [{"params": [0], "lr": 0.000125}],
            "state": {0: {"step": torch.tensor(330000.), "exp_avg": torch.ones(1), "exp_avg_sq": torch.ones(1)}},
        },
        "e1_state": {"source_tree_sha256": "source", "config_hash": "config", "bad_epochs": 0,
                     "scheduler": {"last_epoch": 22, "_last_lr": [0.000125]},
                     "python_rng": (), "torch_rng": torch.get_rng_state(), "numpy_rng": (), "cuda_rng": []},
    }


class E2ResumeValidationTests(unittest.TestCase):
    def check(self, checkpoint):
        return validate_resume_state(checkpoint, expected_epoch=22, source_sha="source", config_sha="config")

    def test_epoch22_continues_at_23_and_keeps_optimizer_progress(self):
        state = self.check(epoch22_fixture())
        self.assertEqual((state["next_epoch"], state["global_step"], state["lr"]), (23, 330000, 0.000125))

    def test_rejects_wrong_epoch_and_damaged_resume_state(self):
        def replace(section, field, value):
            return lambda c: c[section].__setitem__(field, value)

        cases = [
            ("verified resume epoch", lambda c: c.update(epoch=21)),
            ("source/config", replace("e1_state", "source_tree_sha256", "other")),
            ("source/config", replace("e1_state", "config_hash", "other")),
            ("history", lambda c: c["history"].pop()),
            ("incomplete epoch", lambda c: c["history"][-1]["train"].update(sample_count=8)),
            ("early stopping", replace("e1_state", "bad_epochs", 4)),
            ("optimizer step", lambda c: c["optimizer_state"]["state"][0].update(step=torch.tensor(1.))),
            ("Scheduler epoch", replace("e1_state", "scheduler", {"last_epoch":21, "_last_lr":[0.000125]})),
            ("learning rate", lambda c: c["optimizer_state"]["param_groups"][0].update(lr=0.0005)),
            ("RNG", lambda c: c["e1_state"].pop("cuda_rng")),
        ]
        original = epoch22_fixture()
        for message, mutate in cases:
            with self.subTest(message=message):
                copy = deepcopy(original)
                mutate(copy)
                with self.assertRaisesRegex(ValueError, message):
                    self.check(copy)
