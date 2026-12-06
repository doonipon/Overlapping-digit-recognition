"""E2-A/B/C/D/E experiment sampling utilities; preserve E1 data and validation."""
from collections import Counter
import math

import torch
from torch.utils.data import WeightedRandomSampler

from overlap_digits.labels import decode_class_id, encode_labels

GROUPS = ("single", "double_same", "double_diff")
OVERLAP_BINS = ("none", "low", "medium", "high")


def classify_row(row):
    if not isinstance(row, dict):
        raise ValueError("Manifest row must be an object")
    class_id = row.get("class_id")
    labels = row.get("labels")
    if type(class_id) is not int or not 0 <= class_id < 65:
        raise ValueError("Invalid class_id")
    if type(labels) is not list or encode_labels(labels) != class_id:
        raise ValueError("labels/class_id mismatch")
    canonical = decode_class_id(class_id)
    if labels != canonical:
        raise ValueError("labels are not canonical")
    if len(labels) == 1:
        if row.get("overlap_bin") not in (None, "single"):
            raise ValueError("Single sample must not carry a pair overlap bin")
        return "single", None
    overlap = row.get("overlap_bin")
    if overlap not in OVERLAP_BINS:
        raise ValueError("Pair sample has invalid overlap_bin")
    return ("double_same" if labels[0] == labels[1] else "double_diff"), overlap


def validate_mix(mix):
    if not isinstance(mix, dict) or set(mix) != set(GROUPS):
        raise ValueError("Target mix must define exactly single/double_same/double_diff")
    values = {}
    for group in GROUPS:
        value = mix[group]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Target probabilities must be finite nonnegative numbers")
        values[group] = float(value)
    if not math.isclose(sum(values.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Target probabilities must sum to 1")
    return values


def _describe_rows(rows):
    group_counts = Counter()
    class_counts = Counter()
    overlap_counts = Counter()
    class_by_group = Counter()
    overlap_by_group = Counter()
    descriptors = []
    for row in rows:
        group, overlap = classify_row(row)
        class_id = row["class_id"]
        descriptors.append((group, class_id, overlap))
        group_counts[group] += 1
        class_counts[class_id] += 1
        class_by_group[(group, class_id)] += 1
        if overlap is not None:
            overlap_counts[overlap] += 1
            overlap_by_group[(group, overlap)] += 1
    summary = {
        "row_count": len(rows),
        "group_counts": dict(group_counts),
        "class_counts": dict(class_counts),
        "overlap_counts": dict(overlap_counts),
        "class_by_group": dict(class_by_group),
        "overlap_by_group": dict(overlap_by_group),
    }
    return descriptors, summary


def summarize_rows(rows):
    return _describe_rows(rows)[1]


def expected_draw_distribution(rows, mix, num_samples=None, overlap_targets=None):
    probabilities = validate_mix(mix)
    summary = summarize_rows(rows)
    count = len(rows) if num_samples is None else num_samples
    if type(count) is not int or count <= 0:
        raise ValueError("num_samples must be a positive integer")
    if any(summary["group_counts"].get(group, 0) == 0 and probabilities[group] > 0 for group in GROUPS):
        raise ValueError("A positively weighted group has no rows")
    sample_probability = sample_weights(rows, probabilities, overlap_targets).tolist()
    group_draws = {g: count * probabilities[g] for g in GROUPS}
    expected_unique = {}
    expected_repeat_draws = {}
    for group in GROUPS:
        expected_unique[group] = sum(1.0 - (1.0 - sample_probability[i]) ** count
                                     for i, row in enumerate(rows)
                                     if classify_row(row)[0] == group)
        expected_repeat_draws[group] = group_draws[group] - expected_unique[group]
    class_draws = {}
    class_draws_by_group = {group: {} for group in GROUPS}
    overlap_draws = {}
    overlap_draws_by_group = {group: {} for group in GROUPS}
    for i, row in enumerate(rows):
        group, overlap = classify_row(row)
        draws = count * sample_probability[i]
        class_id = row["class_id"]
        class_draws[str(class_id)] = class_draws.get(str(class_id), 0.0) + draws
        class_draws_by_group[group][str(class_id)] = class_draws_by_group[group].get(str(class_id), 0.0) + draws
        if overlap is not None:
            overlap_draws[overlap] = overlap_draws.get(overlap, 0.0) + draws
            overlap_draws_by_group[group][overlap] = overlap_draws_by_group[group].get(overlap, 0.0) + draws
    return {
        "num_samples": count,
        "group_draws": group_draws,
        "expected_unique_rows_by_group": expected_unique,
        "expected_repeat_draws_by_group": expected_repeat_draws,
        "class_draws": class_draws,
        "class_draws_by_group": class_draws_by_group,
        "overlap_draws": overlap_draws,
        "overlap_draws_by_group": overlap_draws_by_group,
    }


def validate_overlap_targets(targets):
    if not isinstance(targets, dict) or set(targets) != {"double_same", "double_diff"}:
        raise ValueError("Overlap targets must define exactly both pair groups")
    result = {}
    for group in ("double_same", "double_diff"):
        values = targets[group]
        if not isinstance(values, dict) or set(values) != set(OVERLAP_BINS):
            raise ValueError("Each pair group must define all overlap bins")
        checked = {}
        for overlap in OVERLAP_BINS:
            value = values[overlap]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Overlap probabilities must be finite nonnegative numbers")
            checked[overlap] = float(value)
        if not math.isclose(sum(checked.values()), 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Overlap probabilities must sum to one within each pair group")
        result[group] = checked
    return result


def _raked_group_weights(indices, descriptors, counts, group_probability, overlap_target):
    """Fit class and overlap margins over small class×bin cells, not individual rows."""
    class_counts = Counter(descriptors[index][1] for index in indices)
    classes = sorted(class_counts)
    if not classes:
        if group_probability:
            raise ValueError("Positive target group has no classes")
        return {}
    class_target = {class_id: group_probability / len(classes) for class_id in classes}
    if overlap_target is None:
        overlap_counts = Counter(descriptors[index][2] for index in indices)
        total = len(indices)
        overlap_target = {key: group_probability * value / total for key, value in overlap_counts.items()}
    else:
        overlap_target = {key: group_probability * value for key, value in overlap_target.items()}
    for overlap, probability in overlap_target.items():
        if probability > 0 and not any(descriptors[index][2] == overlap for index in indices):
            raise ValueError(f"Positive overlap target has no source rows: {overlap}")
    cell_counts = Counter((descriptors[index][1], descriptors[index][2]) for index in indices)
    cells = {cell: class_target[cell[0]] * cell_counts[cell] / sum(
        count for (class_id, _), count in cell_counts.items() if class_id == cell[0]
    ) for cell in cell_counts}
    if overlap_target is not None:
        for overlap, probability in overlap_target.items():
            if probability > 0 and not any(key[1] == overlap for key in cells):
                raise ValueError(f"Positive overlap target has no class×bin support: {overlap}")
        max_iterations = 10000
        for _ in range(max_iterations):
            for class_id, target in class_target.items():
                current = sum(value for (candidate, _), value in cells.items() if candidate == class_id)
                if target and current <= 0:
                    raise ValueError("Class margin is infeasible for overlap targets")
                factor = target / current if current else 0.0
                for key in list(cells):
                    if key[0] == class_id:
                        cells[key] *= factor
            for overlap, target in overlap_target.items():
                current = sum(value for (_, candidate), value in cells.items() if candidate == overlap)
                if target and current <= 0:
                    raise ValueError("Overlap margin is infeasible for class targets")
                factor = target / current if current else 0.0
                for key in list(cells):
                    if key[1] == overlap:
                        cells[key] *= factor
            class_error = max(abs(sum(value for (c, _), value in cells.items() if c == c0) - target)
                              for c0, target in class_target.items())
            overlap_error = max(abs(sum(value for (_, b), value in cells.items() if b == b0) - target)
                                for b0, target in overlap_target.items())
            if max(class_error, overlap_error) <= 1e-12:
                break
        else:
            raise ValueError("Requested class/overlap margins are infeasible or did not converge")
    return {index: cells[(descriptors[index][1], descriptors[index][2])] /
            cell_counts[(descriptors[index][1], descriptors[index][2])] for index in indices}


def sample_weights(rows, mix, overlap_targets=None):
    probabilities = validate_mix(mix)
    descriptors, summary = _describe_rows(rows)
    if not rows:
        raise ValueError("Cannot sample an empty Manifest")
    for group, probability in probabilities.items():
        if probability > 0 and summary["group_counts"].get(group, 0) == 0:
            raise ValueError(f"No rows for positively weighted group: {group}")
    overlap_targets = validate_overlap_targets(overlap_targets) if overlap_targets is not None else None
    weights = [0.0] * len(rows)
    for group in GROUPS:
        indices = [i for i, descriptor in enumerate(descriptors) if descriptor[0] == group]
        probability = probabilities[group]
        if not indices:
            continue
        if group == "single":
            counts = Counter(descriptors[i][1] for i in indices)
            classes = len(counts)
            for i in indices:
                weights[i] = probability / classes / counts[descriptors[i][1]]
        elif overlap_targets is None:
            # Preserve the E2-A uniform-within-group law; locked Manifest quotas
            # make this also class-balanced for the accepted E1 dataset.
            for i in indices:
                weights[i] = probability / len(indices)
        else:
            fitted = _raked_group_weights(indices, descriptors, None, probability,
                                          overlap_targets[group])
            for i, value in fitted.items():
                weights[i] = value
    tensor = torch.tensor(weights, dtype=torch.double)
    if tensor.numel() != len(rows) or not torch.isfinite(tensor).all() or (tensor < 0).any():
        raise ValueError("Invalid weighted sampler weights")
    if not math.isclose(float(tensor.sum()), 1.0, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Per-sample weights do not normalize to one")
    return tensor


class RecordingWeightedRandomSampler(WeightedRandomSampler):
    """Weighted sampler that records actual yielded row/class/group/bin counts."""

    def __init__(self, rows, mix, num_samples, *, generator=None, overlap_targets=None):
        if type(num_samples) is not int or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer")
        self.rows = rows
        self.mix = validate_mix(mix)
        self.overlap_targets = validate_overlap_targets(overlap_targets) if overlap_targets is not None else None
        # Phân loại Manifest một lần; không lặp validation cho từng draw/epoch.
        descriptors, summary = _describe_rows(rows)
        if not rows:
            raise ValueError("Cannot sample an empty Manifest")
        for group, probability in self.mix.items():
            if probability > 0 and summary["group_counts"].get(group, 0) == 0:
                raise ValueError(f"No rows for positively weighted group: {group}")
        tensor = sample_weights(rows, self.mix, self.overlap_targets)
        weights = tensor.tolist()
        self.row_groups = [group for group, _, _ in descriptors]
        self.row_classes = [str(class_id) for _, class_id, _ in descriptors]
        self.row_overlaps = [overlap for _, _, overlap in descriptors]
        self.last_draw_counts = None
        weight_tensor = torch.tensor(weights, dtype=torch.double)
        if (weight_tensor.numel() != len(rows) or not torch.isfinite(weight_tensor).all()
                or (weight_tensor < 0).any()
                or not math.isclose(float(weight_tensor.sum()), 1.0, rel_tol=0, abs_tol=1e-10)):
            raise ValueError("Invalid weighted sampler weights")
        super().__init__(weight_tensor, num_samples=num_samples,
                         replacement=True, generator=generator)

    def __iter__(self):
        groups = Counter()
        classes = Counter()
        overlaps = Counter()
        class_by_group = Counter()
        overlap_by_group = Counter()
        drawn = 0
        status = "partial"
        try:
            for index in super().__iter__():
                index = int(index)
                group = self.row_groups[index]
                overlap = self.row_overlaps[index]
                groups[group] += 1
                classes[self.row_classes[index]] += 1
                class_by_group[(group, self.row_classes[index])] += 1
                if overlap is not None:
                    overlaps[overlap] += 1
                    overlap_by_group[(group, overlap)] += 1
                drawn += 1
                yield index
            status = "complete" if drawn == self.num_samples else "partial"
        finally:
            self.last_draw_counts = {
                "status": status,
                "drawn": drawn,
                "requested": self.num_samples,
                "group_counts": dict(groups),
                "class_counts": dict(classes),
                "overlap_counts": dict(overlaps),
                "class_counts_by_group": {f"{g}:{c}": n for (g, c), n in class_by_group.items()},
                "overlap_counts_by_group": {f"{g}:{b}": n for (g, b), n in overlap_by_group.items()},
            }


def make_sampler(rows, mix, num_samples, *, generator=None, overlap_targets=None):
    return RecordingWeightedRandomSampler(rows, mix, num_samples, generator=generator,
                                          overlap_targets=overlap_targets)
