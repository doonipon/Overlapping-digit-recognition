# P04 · Evidence và hướng dẫn reviewer

## Pilot chính thức · bàn giao reviewer

Xem [audit pilot](P04_PILOT_AUDIT.md), [notebook kết quả đã làm sạch](pilot/notebooks/P04_pilot_results_sanitized.ipynb), [regression mới](final-verification/verification.json) và [manifest xuất bản](PUBLISH_MANIFEST.json). Các log và báo cáo bên dưới mô tả những giai đoạn trước pilot.

1. Checkout sạch source `832bdb0c6e29f13576785b2aececb5a56be081de`. Dùng notebook gốc `notebooks/p04_training_colab.ipynb`. Nhận bundle và quyền truy cập checkpoint cần thiết từ người dùng qua kênh riêng.
2. Đối chiếu SHA-256 ZIP `4bacd70975ecf84165f5f8e7450d93123e57dae2ce2968d1f4bbdf129b714928`, giải nén ngoài checkout rồi chạy `sha256sum -c integrity/SHA256SUMS`. So manifest, registry và config với [metadata khóa](pilot/data-lock/lock-metadata.json).
3. Chọn Colab CPU. Đặt `SOURCE_DIR` trỏ checkout, `EXPECTED_HEAD` đúng SHA, `USE_TEMPORARY_DEPENDENCIES=False`. Điền `MANIFESTS` bằng train/val, `REGISTRY`, `CONFIG` từ bundle và `OUTPUT_ROOT` trên Drive của reviewer. Chọn `RUN_ID` mới. Overfit dùng `OVERFIT_STEPS=150`, `OVERFIT_MAX_LOSS=0.15`, `OVERFIT_MIN_ACCURACY=1.0`. Khi được phép chạy, dùng `CONFIRMED_PILOT=True`, `RESUME=False`, `STAGE_END_EPOCH=1` và lưu evidence epoch 1.
4. Mở runtime mới. Giữ SHA/config/bundle/RUN_ID của chính lần chạy độc lập, đặt `RESUME=True`, `STAGE_END_EPOCH=None`. Kiểm weights, Adam, epoch, metadata, history, SHA best cũ và best cuối. Resume có thể khác số học do runtime và thứ tự shuffle.
5. Đối chiếu learning curves và quy tắc best theo validation. Ghi riêng kết quả thật, môi trường và sai khác. Báo cáo với Issue #19 để Phương quyết định nghiệm thu.

## Kết quả local

- `logs/unittest-local.log` ghi toàn bộ regression trên checkout P04.
- `logs/unittest-isolated.log` ghi smoke và resume bằng CapsNet thật, dùng source P03 và Margin Loss PR #30 đã pin, trên tensor fixture. Module được nạp trong một tiến trình kiểm thử cách ly. Không có kết quả pilot MNIST hoặc Colab trong hai log.
- `smoke_fixture.json` ghi metrics, shape, gradient và kiểm tra validation state trên tensor fixture.
- `environment.json` ghi Python, PyTorch, thiết bị và kết quả test local.
- `source_provenance.json` ghi HEAD, hash file của working tree tại lần chạy và SHA của source dùng trong kiểm thử cách ly.
- [Báo cáo P04](P04_FINAL_REPORT.md) đối chiếu từng hạng mục với evidence.
- [Hướng dẫn đọc code](../../P04_CODE_GUIDE.md) theo dấu một batch và checkpoint.

## Chạy lại local

Dùng checkout đúng HEAD P04 và áp dụng phần diff đang review. Chuẩn bị môi trường có PyTorch, NumPy và Pillow. Chạy tại thư mục repo.

```powershell
$env:PYTHONPATH = 'src'
python -B -m unittest discover -s tests -v
git diff --check
```

Test CapsNet sẽ skip nếu checkout còn thiếu model hoặc Margin Loss. Có thể tái lập kiểm thử tích hợp trên bản checkout cách ly với các file dưới đây. Lấy bằng `git archive` hoặc `git show` từ đúng Git object, giữ nguyên đường dẫn tương đối. Sau khi thêm file vào bản cách ly, chạy `python -B -m unittest discover -s tests -p 'test_p04_integration.py' -v`.

| Đường dẫn | Source |
| --- | --- |
| `src/overlap_digits/models/` | `30366c3ccc8cb7bfc78af3e855d5b78836f8ff6a` |
| `src/overlap_digits/losses.py` | `ac8508bb4ea26e367577677cc67c0b82f63d8aa2` |
| `configs/p04_pilot_v1.json` | PR #30, cùng SHA. Dùng để đối chiếu đề xuất, cần config đã duyệt để chạy pilot. |

## Chạy Colab và thử ngắt/resume

1. Mở `notebooks/p04_training_colab.ipynb` trên Colab. Chọn Python 3.11+ và loại accelerator theo config đã duyệt. Python, PyTorch và GPU khả dụng sẽ in ở đầu notebook.
2. Chuẩn bị checkout Git P04 đã xác thực vào `/content` hoặc Drive. Điền `SOURCE_DIR`, `EXPECTED_HEAD` trong cell 1. Với kiểm thử cách ly, cung cấp Git objects trên và bật `USE_TEMPORARY_DEPENDENCIES`. Giữ cờ này tắt với source tích hợp chính thức.
3. Đặt manifest, PNG và config generator đúng layout bundle P02 lên Drive. Cung cấp toàn bộ manifest synthetic đã khóa và JSON source split registry. Điền `MANIFESTS`, `REGISTRY`, `CONFIG` và `OUTPUT_ROOT`. Pilot B3.1 có 130 mẫu train và thiếu tập val nên cần bundle khác đã xác nhận.
4. Chốt số bước, ngưỡng loss và accuracy overfit trước khi chạy. Điền `OVERFIT_STEPS`, `OVERFIT_MAX_LOSS`, `OVERFIT_MIN_ACCURACY`, và một `RUN_ID` mới. Chạy nhóm 1–4. Mong đợi preflight in số mẫu hai split và sinh smoke/overfit JSON. Nếu overfit không đạt, đọc loss history và sample IDs để điều tra.
5. Sau khi xác nhận config, dữ liệu và source chính thức, bật `CONFIRMED_PILOT`. Đặt `STAGE_END_EPOCH = 1`, chạy nhóm 5–6. Kiểm tra `checkpoints/last.pt`, `best.pt`, CSV, PNG và JSON benchmark. Mở phiên runtime mới, giữ RUN_ID, config, source và dữ liệu, bật `RESUME`, đặt `STAGE_END_EPOCH = None`, chạy lại các nhóm. Epoch đầu phải bằng epoch cũ cộng 1. Khi accuracy không cải thiện, kiểm tra SHA-256 best trước và sau giống nhau.
6. Tải thư mục evidence `session-*` về. Chia sẻ JSON, CSV, PNG và notebook có outputs đã bỏ các đường dẫn Drive riêng tư. Để checkpoint trên Drive ở thư mục được reviewer cấp quyền và đối chiếu với `checkpoint_metadata.json`.

Mỗi lần resume chỉ có một tiến trình ghi vào cùng RUN_ID. Các lần kiểm thử khác dùng RUN_ID riêng. Peak RSS là đỉnh toàn tiến trình Colab. VRAM là số liệu allocator PyTorch trong phiên pilot.

## Xử lý lượt chạy dở và resume

- Nếu `RUN_ID` đã tồn tại mà chưa có `last.pt`, chọn RUN_ID mới để giữ lại log cũ. Nếu có `last.pt`, dùng cùng RUN_ID cùng source/config/bundle, bật `RESUME` và đặt đích epoch lớn hơn epoch đã hoàn tất.
- Khi Colab disconnect, mở runtime mới và chạy lại các cell thiết lập. `restore_preflight.json` chỉ xuất sau khi các assertion về model, Adam, metadata, epoch và history qua. Sau train, `resume_verification.json` ghi thêm kết quả nối history, weights cập nhật và hash best.
- Xem [báo cáo vòng review hiện tại](P04_REVIEW_02.md) và [kết quả test](local-review-02/verification.json). Evidence ở thư mục gốc là kết quả lịch sử.
