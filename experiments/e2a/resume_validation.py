"""Check continuity of an E2 checkpoint before the next epoch."""

import math

import torch


def validate_resume_state(checkpoint, *, expected_epoch, source_sha, config_sha):
    epoch = checkpoint["epoch"]
    if type(epoch) is not int or epoch < 1 or epoch != expected_epoch:
        raise ValueError("Checkpoint epoch differs from the verified resume epoch")
    cfg = checkpoint["config"]
    state = checkpoint.get("e1_state", {})
    if state.get("source_tree_sha256") != source_sha or state.get("config_hash") != config_sha:
        raise ValueError("Checkpoint training source/config identity differs")
    history = checkpoint.get("history")
    if not isinstance(history, list) or [entry.get("epoch") for entry in history] != list(range(1, epoch + 1)):
        raise ValueError("Incomplete or nonconsecutive training history")
    draws = cfg["e2_experiment"]["num_samples_per_epoch"]
    if any(entry["train"]["sample_count"] != draws for entry in history):
        raise ValueError("Resume history contains an incomplete epoch")
    best_epoch = checkpoint["best_epoch"]
    bad = state.get("bad_epochs")
    if (not 1 <= best_epoch <= epoch or type(bad) is not int or bad != epoch - best_epoch
            or not history[best_epoch - 1].get("is_best")
            or any(entry.get("is_best") for entry in history[best_epoch:])
            or history[best_epoch - 1]["validation"]["all_label_accuracy"]
               != checkpoint["best_val_all_label_accuracy"]):
        raise ValueError("Best epoch, validation score or early stopping state differs from history")

    optimizer = checkpoint["optimizer_state"]
    groups = optimizer["param_groups"]
    saved_states = optimizer["state"]
    steps = epoch * math.ceil(draws / cfg["batch_size"])
    params = [p for group in groups for p in group["params"]]
    if not params or set(saved_states) != set(params):
        raise ValueError("Missing optimizer state for a model parameter")
    for item in saved_states.values():
        if item.get("step") != steps or not all(torch.is_tensor(item.get(k)) for k in ("exp_avg", "exp_avg_sq")):
            raise ValueError("Adam moments or optimizer step differs from completed epochs")

    scheduler = state.get("scheduler")
    lr = [group["lr"] for group in groups]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in lr):
        raise ValueError("Invalid optimizer learning rate")
    if "learning_rate" in history[-1] and lr[0] != history[-1]["learning_rate"]:
        raise ValueError("Optimizer learning rate differs from history")
    if cfg["scheduler"] == "plateau":
        if (not isinstance(scheduler, dict) or scheduler.get("last_epoch") != epoch
                or scheduler.get("_last_lr") != lr):
            raise ValueError("Scheduler epoch or learning rate differs from optimizer")
    elif scheduler is not None:
        raise ValueError("Unexpected scheduler state")
    if not {"python_rng", "torch_rng", "numpy_rng", "cuda_rng"} <= state.keys():
        raise ValueError("Incomplete checkpoint RNG state")
    return {"epoch": epoch, "next_epoch": epoch + 1, "global_step": steps,
            "lr": lr[0], "best_epoch": best_epoch, "bad_epochs": bad}
