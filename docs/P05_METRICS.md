# P05-A — Metrics cho 65 lớp

## Mục tiêu và hai chỉ số

Issue #22 cung cấp hai hàm độc lập với model/checkpoint, để P05-B (Issue #23) dùng sau khi đọc predictions. **All-label accuracy** đo đúng toàn bộ nhãn; **digit-count accuracy** đo đúng số lượng chữ số. Có thể đúng số lượng nhưng sai giá trị, ví dụ true [3,8], pred [3,3].

- all_label_accuracy = số mẫu đúng toàn bộ nhãn / tổng số mẫu.
- digit_count_accuracy = số mẫu đúng số lượng chữ số / tổng số mẫu.

Mẫu status=error luôn sai và vẫn ở mẫu số. Không chia thêm2, không lấy trung bình độ đúng từng chữ số, không lọc error. Kết quả là Python float0..1, không phải phần trăm/string.

## Hợp đồng65 lớp

Tái sử dụng overlap_digits.labels, không có mapping mới:10 lớp đơn và55 lớp đôi, ID0..64. [3] khác [3,3]; [3,8] và [8,3] cùng lớp; cặp lặp được giữ. encode_labels ánh xạ ví dụ thành3/37/42/42. All-label so trực tiếp ID vì mỗi ID đại diện toàn bộ nhãn đã chuẩn hóa. Digit-count gọi decode_class_id cho cả true/pred rồi lấy len(labels); không suy ra số lượng dự đoán từ nhãn thật.

## Ví dụ tính tay sáu mẫu

Đây là dữ liệu giả để kiểm tra metric, **không phải accuracy CapsNet**.

| Mẫu | True | Pred | Status | All-label đúng | Digit-count đúng |
|---|---|---|---|---|---|
|1|[3]|[3]|ok|Có|Có|
|2|[3]|[3,3]|ok|Không|Không|
|3|[3,8]|[8,3]|ok|Có|Có|
|4|[3,8]|[3,3]|ok|Không|Có|
|5|[3,3]|[3,3]|ok|Có|Có|
|6|[1,2]|None|error|Không|Không|

All-label =3/6=0.5; digit-count =4/6≈0.6666666666666666.

## API và validation

```python
all_label_accuracy(true_class_ids, pred_class_ids, statuses=None)
digit_count_accuracy(true_class_ids, pred_class_ids, statuses=None)
```

- Containers phải là list hoặc tuple đúng kiểu; không nhận generator, array/tensor, string/dict hoặc container subclass.
- true/pred/status có cùng độ dài, batch không rỗng.
- ID phải là Python int đúng kiểu0..64; không nhận bool/float/string/int subclass hoặc tự ép kiểu.
- statuses=None tương đương toàn ok; từng status phải là chuỗi đúng kiểu, giá trị chính xác ok hoặc error.
- ok: pred phải là ID hợp lệ; None gây TypeError.
- error: pred phải là None; mọi giá trị khác gây ValueError.
- true ID luôn hợp lệ, kể cả error row.
- TypeError cho sai kiểu; ValueError cho batch rỗng, sai độ dài, ID ngoài miền, status sai giá trị hoặc error/pred không nhất quán.
- Không sửa input, kể cả khi validation thất bại; không đọc file hoặc phụ thuộc PyTorch/NumPy/pandas.

## Ví dụ chạy được

```python
from overlap_digits.labels import encode_labels
from overlap_digits.metrics import all_label_accuracy, digit_count_accuracy

true_labels = [[3], [3], [3, 8], [3, 8], [3, 3], [1, 2]]
pred_labels = [[3], [3, 3], [8, 3], [3, 3], [3, 3]]
true_ids = [encode_labels(labels) for labels in true_labels]
pred_ids = [encode_labels(labels) for labels in pred_labels] + [None]
statuses = ["ok"] * 5 + ["error"]

assert all_label_accuracy(true_ids, pred_ids, statuses) == 0.5
assert digit_count_accuracy(true_ids, pred_ids, statuses) == 4 / 6
```

## Tích hợp Prediction CSV v1

Schema: run_id,sample_id,true_class_id,pred_class_id,inference_ms,status.
P05-B chịu trách nhiệm đọc, validate đủ/duy nhất sample_id, join đúng manifest/run và chuyển các trường text CSV sang Python int sau kiểm tra hợp lệ. Chuyển ô pred rỗng thành None chỉ khi status=error; không truyền chuỗi rỗng hoặc chuỗi ID thẳng vào metric. Không sửa lỗi dữ liệu bằng ép bool/float thành int hoặc tự đổi status.

Sau bước đọc/kiểm tra CSV, truyền ba cột true_class_id, pred_class_id, status vào hai hàm. Giữ đầy đủ error rows trong batch; không lọc mất mẫu trước khi gọi metric. Metrics không phát hiện mẫu bị thiếu/trùng, run_id lẫn nhau hoặc nhãn bị gán nhầm manifest — P05-B phải kiểm tra các điều đó. prediction status=error biểu thị lỗi xử lý, không phải model tự phát hiện ảnh ngoài phạm vi.

## Chạy tests

Từ thư mục root workspace, dùng Python hiện có có đủ dependencies cho regression:

```powershell
$env:PYTHONPATH = "src"
python -B -m unittest discover -s tests -p "test_metrics.py" -v
python -B -m unittest discover -s tests -p "test_*.py" -v
```

Có thể thay python bằng đường dẫn .venv phù hợp. Riêng metrics/tests mới chỉ dùng standard library và labels. Tests kiểm tra ví dụ tính tay, error denominator, validation, immutability và toàn4225 cặp class IDs bằng mapping chính thức.

## Phạm vi và giới hạn

Không bao gồm CSV reader/writer, inference, exporter, manifest join, grouping/reporting, ảnh lỗi, checkpoint loading, P05-B hoặc P06. Không thêm dependency. Chưa đánh giá mô hình thật, không kết luận accuracy hoặc nghiệm thu P05 từ các ví dụ giả. Cần Quỳnh Anh review độc lập và phối hợp doonipon về adapter CSV trước khi dùng vào đánh giá thực tế.
