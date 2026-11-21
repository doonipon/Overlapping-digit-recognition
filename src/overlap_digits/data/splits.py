"""Bảng chia nguồn MNIST trước khi sinh ảnh, độc lập với kiểm tra Manifest.

Thuật toán v1: lấy phần nguyên của số nguồn mỗi chữ số chia 10 cho validation,
rồi phân bổ các chỗ còn lại theo phần dư giảm dần; nếu bằng nhau, ưu tiên chữ
số nhỏ hơn. Xáo trộn chỉ số gốc của từng nhóm theo thứ tự chữ số 0 đến 9 bằng
một bộ sinh số ngẫu nhiên cục bộ random.Random(seed).
Trả về các ID sắp theo chỉ số gốc. Muốn tái lập phải giữ nguyên thứ tự nhãn,
seed và cách triển khai Random/shuffle của Python. Module không chốt seed
chính thức hoặc khóa dữ liệu; hash của ID không xác minh nội dung ảnh.
"""

from collections.abc import Iterable, Mapping
import hashlib
import json
import random
import re

_SIZES = {"train": 54000, "val": 6000, "test": 10000}
_SOURCE = re.compile(r"mnist-(train|test)-([0-9]{6})")


def _labels(values, size):
    """Chỉ nhận int Python; bên gọi phải kiểm tra và chuyển scalar từ mảng trước."""
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise TypeError("labels must be an iterable of Python integers")
    result = []
    for label in values:
        if type(label) is not int:
            raise TypeError("labels must be Python integers, not bool or float")
        if not 0 <= label <= 9:
            raise ValueError("labels must be in 0..9")
        result.append(label)
        if len(result) > size:
            raise ValueError(f"expected exactly {size} labels")
    if len(result) != size:
        raise ValueError(f"expected exactly {size} labels")
    return result


def build_mnist_source_split_registry(train_labels, test_labels, *, seed):
    """Trả về dict[str, tuple[str, ...]] chứa 54000/6000/10000 ID nguồn.

    Nhãn phải là int Python, giữ thứ tự trong từng tập MNIST gốc. Seed bắt buộc
    là int Python không âm. Không đổi đầu vào hoặc trạng thái ngẫu nhiên toàn cục.
    """
    if type(seed) is not int:
        raise TypeError("seed must be a Python integer")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    labels = _labels(train_labels, 60000)
    _labels(test_labels, 10000)
    groups = [[] for _ in range(10)]
    for index, digit in enumerate(labels):
        groups[digit].append(index)
    counts = [len(group) // 10 for group in groups]
    priority = sorted(range(10), key=lambda d: (-(len(groups[d]) % 10), d))
    for digit in priority[:6000 - sum(counts)]:
        counts[digit] += 1
    rng = random.Random(seed)
    validation = set()
    for digit, group in enumerate(groups):
        rng.shuffle(group)
        validation.update(group[:counts[digit]])
    registry = {
        "train": tuple(f"mnist-train-{i:06d}" for i in range(60000) if i not in validation),
        "val": tuple(f"mnist-train-{i:06d}" for i in sorted(validation)),
        "test": tuple(f"mnist-test-{i:06d}" for i in range(10000)),
    }
    validate_source_split_registry(registry)
    return registry


def _validated_registry(registry):
    if not isinstance(registry, Mapping):
        raise TypeError("registry must be a mapping")
    if set(registry) != set(_SIZES):
        raise ValueError("registry must contain exactly train, val, test")
    result = {}
    seen = set()
    for split, size in _SIZES.items():
        values = registry[split]
        if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
            raise TypeError("each split must contain an iterable of source IDs")
        ids = set()
        partition = "test" if split == "test" else "train"
        limit = 10000 if split == "test" else 60000
        for source_id in values:
            match = _SOURCE.fullmatch(source_id) if isinstance(source_id, str) else None
            if match is None or match[1] != partition or int(match[2]) >= limit:
                raise ValueError(f"invalid source ID for {split}: {source_id!r}")
            if source_id in ids or source_id in seen:
                raise ValueError(f"duplicate or cross-split source ID: {source_id}")
            ids.add(source_id)
            if len(ids) > size:
                raise ValueError(f"{split} must contain exactly {size} sources")
        if len(ids) != size:
            raise ValueError(f"{split} must contain exactly {size} sources")
        seen.update(ids)
        result[split] = ids
    # Chỉ số đúng miền, không trùng và đủ số lượng bảo đảm phủ toàn bộ nguồn.
    return result


def validate_source_split_registry(registry):
    """Báo TypeError/ValueError nếu sai ID, số lượng, độ phủ hoặc giao nguồn.

    Nhận Mapping[str, Iterable[str]]; iterable chỉ duyệt một lần sẽ bị tiêu thụ.
    Chỉ kiểm tra cấu trúc. Để xác minh phân tầng, seed và nội dung ảnh, cần thêm
    nhãn theo thứ tự gốc, đầu vào tạo registry và bằng chứng về nguồn dữ liệu.
    Trả về None nếu hợp lệ.
    """
    _validated_registry(registry)


def source_split_registry_fingerprint(registry):
    """Tính SHA-256 của JSON ASCII gọn [[split, các ID đã sắp], ...].

    Thứ tự split luôn là train/val/test, không phụ thuộc thứ tự đầu vào.
    So sánh với hash được duyệt riêng để kiểm tra dữ liệu đã khóa; hàm này
    không tự tạo hoặc phê duyệt việc khóa dữ liệu.
    """
    normalized = _validated_registry(registry)
    payload = [[split, sorted(normalized[split])] for split in _SIZES]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()


def assert_source_membership(records, registry):
    """Kiểm tra source_ids của mỗi bản ghi synthetic thuộc đúng split đã chia.

    Mỗi bản ghi là mapping có domain='synthetic', split và source_ids dạng list
    hoặc tuple không rỗng. Từ chối bản ghi real hoặc thiếu domain.
    Cần chạy Manifest validator riêng để kiểm tra schema, hai nguồn khác nhau
    của mẫu đôi, nhãn và các trường còn lại. Hàm chỉ kiểm tra nguồn thuộc đúng
    split và trả về None nếu hợp lệ.
    """
    allowed = _validated_registry(registry)
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("record must be a mapping")
        if record.get("domain") != "synthetic":
            raise ValueError("membership check requires synthetic records")
        split = record.get("split")
        if not isinstance(split, str) or split not in allowed:
            raise ValueError("record must declare train, val or test")
        ids = record.get("source_ids")
        if not isinstance(ids, (list, tuple)) or not ids:
            raise ValueError("source_ids must be a nonempty list or tuple")
        for source_id in ids:
            if not isinstance(source_id, str) or source_id not in allowed[split]:
                raise ValueError(f"source {source_id!r} is not a member of {split}")
