"""Hai chỉ số đánh giá nhãn 65 lớp, độc lập với model và Prediction CSV reader."""

from .labels import CLASS_COUNT, decode_class_id

__all__ = ["all_label_accuracy", "digit_count_accuracy"]


def _validate_inputs(true_class_ids, pred_class_ids, statuses):
    """Xác thực batch không rỗng; trả statuses mà không sửa input của bên gọi."""
    for name, values in (("true_class_ids", true_class_ids),
                         ("pred_class_ids", pred_class_ids)):
        if type(values) not in (list, tuple):
            raise TypeError(f"{name} must be a list or tuple")
    if not true_class_ids:
        raise ValueError("batch must not be empty")
    if len(true_class_ids) != len(pred_class_ids):
        raise ValueError("true_class_ids and pred_class_ids must have equal lengths")
    if statuses is None:
        statuses = ("ok",) * len(true_class_ids)
    elif type(statuses) not in (list, tuple):
        raise TypeError("statuses must be None, a list or tuple")
    if len(statuses) != len(true_class_ids):
        raise ValueError("statuses must have the same length as class IDs")

    for index, (true_id, pred_id, status) in enumerate(
            zip(true_class_ids, pred_class_ids, statuses)):
        if type(status) is not str:
            raise TypeError(f"statuses[{index}] must be a string")
        if status not in ("ok", "error"):
            raise ValueError(f"statuses[{index}] must be 'ok' or 'error'")
        _validate_class_id(true_id, "true_class_ids", index)
        if status == "ok":
            _validate_class_id(pred_id, "pred_class_ids", index)
        elif pred_id is not None:
            raise ValueError(f"pred_class_ids[{index}] must be None when status is 'error'")
    return statuses


def _validate_class_id(class_id, name, index):
    """Chỉ nhận Python int trong miền nhãn chính thức; bool không được ép thành int."""
    if type(class_id) is not int:
        raise TypeError(f"{name}[{index}] must be a Python int")
    if not 0 <= class_id < CLASS_COUNT:
        raise ValueError(f"{name}[{index}] must be in [0,{CLASS_COUNT - 1}]")


def all_label_accuracy(true_class_ids, pred_class_ids, statuses=None):
    """Trả float tỷ lệ đúng toàn bộ nhãn trên tổng số mẫu, gồm cả error rows.

    Nhận list/tuple Python int 0..64, cùng độ dài và không rỗng. statuses
    mặc định toàn 'ok'; 'error' yêu cầu pred=None và luôn tính sai.
    Class ID đã biểu diễn nhãn chuẩn hóa nên so sánh ID giữ được cặp lặp.
    Input sai báo TypeError/ValueError; không sửa input hoặc đọc file CSV.
    """
    statuses = _validate_inputs(true_class_ids, pred_class_ids, statuses)
    correct = sum(status == "ok" and true_id == pred_id
                  for true_id, pred_id, status in
                  zip(true_class_ids, pred_class_ids, statuses))
    return correct / len(true_class_ids)


def digit_count_accuracy(true_class_ids, pred_class_ids, statuses=None):
    """Trả float tỷ lệ đúng số lượng chữ số, không yêu cầu đúng giá trị nhãn.

    Hợp đồng input và exception giống all_label_accuracy. Giải mã cả nhãn thật
    lẫn dự đoán bằng mapping chính thức; error rows vẫn ở mẫu số và tính sai.
    Không dùng số lượng thật để suy ra số lượng dự đoán.
    """
    statuses = _validate_inputs(true_class_ids, pred_class_ids, statuses)
    correct = sum(
        status == "ok"
        and len(decode_class_id(true_id)) == len(decode_class_id(pred_id))
        for true_id, pred_id, status in
        zip(true_class_ids, pred_class_ids, statuses)
    )
    return correct / len(true_class_ids)
