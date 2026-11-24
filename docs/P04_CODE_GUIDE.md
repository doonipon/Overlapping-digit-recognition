# Đọc và bảo trì code P04

## Theo dấu một batch

1. Đọc `training/data.py` và `prepare_datasets`. Validator P02 kiểm tra manifest JSONL, nhãn, class ID và sample ID. Audit kiểm tra nguồn dùng chung giữa các split. Registry kiểm tra từng ID synthetic đã được xếp đúng split MNIST gốc. Manifest, config generator và registry có fingerprint để đối chiếu.
2. Đọc `ManifestDataset.__getitem__`. Một dòng manifest dẫn tới PNG xám 36×36. Hàm chia giá trị pixel 8-bit cho 255, thêm chiều channel và trả tensor float32 `[1,36,36]` cùng class ID kiểu int. DataLoader stack thành ảnh `[N,1,36,36]` và nhãn int64 `[N]`. Train shuffle theo seed để đổi thứ tự batch. Validation giữ thứ tự và chỉ dùng nhãn verified. Test chỉ được kiểm tra metadata.
3. Đọc `training/engine.py`, bắt đầu từ `train_one_epoch` và `validate_one_epoch`. Cả hai gọi `_run_epoch`. Mỗi epoch đi hết loader một lần. `_prepare_batch` kiểm tra shape, nhãn và pixel trước forward.
4. Theo `_get_scores` đến `models.CapsNet` và `capsule_lengths` trên source P03. Forward tạo vector capsule, phép chuẩn L2 trên chiều cuối tạo một score mỗi lớp. `losses.MarginLoss` từ PR #30 nhận scores và class IDs.
5. Đọc `training/runner.py::fit`, sau đó đọc `training/checkpoint.py`. Runner gọi train rồi validation, theo dõi best và lưu mỗi epoch. Notebook phụ trách paths, seed, chẩn đoán và xuất evidence.

## Thay đổi tensor

| Bước theo hợp đồng P03/P04 | Batch size 8 |
| --- | --- |
| Ảnh | `[8,1,36,36]` |
| Conv1 | `[8,64,28,28]` |
| Conv2 | `[8,64,10,10]` |
| PrimaryCaps | `[8,800,8]` |
| Votes | `[8,800,65,16]` |
| DigitCaps | `[8,65,16]` |
| Capsule lengths | `[8,65]` |
| Predictions và class IDs | `[8]` mỗi tensor |
| Margin Loss | Scalar |

Bảng mô tả kiến trúc P03. Kiểm thử CPU P04 bằng CapsNet thật quan sát capsule `[2,65,16]` và scores `[2,65]`.

## Loss và cập nhật

Với đúng lớp mục tiêu, Margin Loss phạt bình phương phần thiếu dưới 0.9. Với mỗi lớp còn lại, loss phạt 0.5 lần bình phương phần vượt trên 0.1. Tổng theo 65 lớp rồi lấy trung bình theo số mẫu. Một class ID đại diện toàn bộ nhãn chuẩn hóa, kể cả cặp lặp. `argmax(dim=1)` đúng ID thì mẫu đóng góp 1 vào all-label accuracy.

Train dùng chế độ train, xóa gradient cũ, chạy forward và backward. Backward tính gradient của loss theo trọng số. Adam dùng gradient và các moment tích lũy để cập nhật trọng số, theo learning rate trong config. Engine kiểm tra scores, loss và gradient hữu hạn trước khi update. Validation dùng eval và tắt gradient để chỉ đo loss và accuracy. Epoch loss là tổng của mean từng batch nhân số mẫu trong batch, chia tổng số mẫu. Cách này xử lý đúng batch cuối ngắn hơn.

Smoke test kiểm tra gradient, thay đổi trọng số và validation state. Small-batch overfit lặp lại batch train cố định để phát hiện trường hợp pipeline không học nổi ngay cả khi chỉ có ít mẫu. Khởi tạo model và Adam mới trước khi chạy pilot.

## Checkpoint và sửa lỗi

- `last.pt` chứa state của epoch vừa hoàn thành, gồm trọng số, buffers, các moment Adam, seed, config và provenance. `best.pt` giữ model có validation accuracy cao nhất. Strict `>` giữ checkpoint cũ khi hòa.
- Khi resume, dùng đúng thư mục checkpoint và cùng config, dataset, seed, source và run ID. Runner kiểm tra cặp best/last. Nếu lần ghi best bị ngắt ngay sau last của epoch lập best, runner có thể phục hồi từ last. Chỉ dùng checkpoint do nhóm tạo và tin cậy.
- `epochs` trong `fit` là đích tổng số epoch. Notebook có `STAGE_END_EPOCH` để thử dừng sớm với cùng config. Đổi batch size, optimizer, preprocessing hoặc dữ liệu thì bắt đầu run ID mới. Resume hiện ở ranh giới epoch. Tính trùng khớp tuyệt đối với chạy liên tục chưa được xác minh.
- Lỗi shape/dtype hoặc nhãn thì kiểm tra Dataset và batch trước. Loss/gradient bất thường thì kiểm tra dải ảnh, class ID, source của `capsule_lengths`, tham số Margin Loss và learning rate. Mismatch checkpoint thì đối chiếu `checkpoint_metadata.json`, `dataset.json` và `source_provenance.json`.
- Đọc `training_history.csv` cùng `learning_curves.png` để tìm epoch lệch. Sau khi sửa code, chạy full suite và kiểm tra diff theo hướng dẫn reviewer.

[Hướng dẫn tái lập và evidence](evidence/p04/README.md)

## Review và chạy dở

- `fit(..., on_restore=...)` chạy hàm xác minh sau khi kiểm tra metadata của cả cặp checkpoint và nạp model/Adam, trước khi train epoch tiếp theo. Notebook lưu `restore_preflight.json` chỉ khi các assertion về weights, moments, step, parameter groups, epoch, best và history đạt.
- Sau Colab disconnect, mở runtime mới, giữ config, manifest và SHA cũ, bật `RESUME` với cùng RUN_ID. Nếu chưa có `last.pt`, dùng RUN_ID mới và giữ log cũ. Nếu đổi batch size, tạo run mới. Dùng `STAGE_END_EPOCH` để chia một pilot thành các chặng với config giữ nguyên.
- Điền các đường dẫn bundle tại `MANIFESTS` và `REGISTRY`. Nếu leakage, đối chiếu sample/source IDs với registry gốc và tạo lại bản bundle đã khóa. Nếu checkpoint hỏng hoặc không khớp, đối chiếu SHA, RUN_ID và metadata trước khi chọn bản đã xác minh.
