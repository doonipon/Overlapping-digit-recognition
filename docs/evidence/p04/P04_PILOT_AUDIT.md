# P04 · Audit pilot Colab và resume

**Trạng thái: IMPLEMENTATION AND PILOT COMPLETE – PENDING INDEPENDENT REVIEW / ACCEPTANCE.**

Quỳnh Anh phụ trách vòng train/validation, checkpoint, resume và notebook. Phương phụ trách Margin Loss/config và quyết định nghiệm thu. Thảo phụ trách chạy độc lập. Issue #19 và PR #27 còn mở, PR giữ Draft.

## Source, dữ liệu và config

- Source thực nghiệm `832bdb0c6e29f13576785b2aececb5a56be081de`. Hai runtime báo cáo cùng HEAD, `dirty=false`, không dependency tạm. Toàn bộ 19 file Python trong provenance khớp SHA-256 của Git blobs. CapsNet P03 và Margin Loss PR #30 đã được tích hợp. Mapping `62a73751767c026b6b163226072d9e9fa7381a13`.
- Runtime 1 chạy cell chuẩn bị source với `CONFIRMED_PILOT=False`. Người dùng cho biết đã kiểm checkout sạch, đối chiếu source với Git blobs và bật cờ trước training. Audit này đối chiếu độc lập hash đã lưu; thứ tự thao tác được ghi theo tường thuật của người dùng vì evidence chưa có nhật ký chi tiết của lần bật cờ.
- Dataset `p04-mnist-v1-locked`: train 1.300, validation 325, 65 lớp ở mỗi split, ảnh xám 36×36. Train có 20 ảnh/lớp, val có 5. Registry source-first seed 42, leakage 0. Không chọn config hay checkpoint bằng test. Audit đối chiếu ZIP bundle, 1.638 hash, manifest, registry và config generator. DataLoader đọc lại đủ 1.625 ảnh local, batch cuối train 4, val 5.
- QA kết hợp gồm 142 ảnh có xác minh tự động và thủ công, 1.483 ảnh xác minh tự động. Bảy cặp r=0 được giữ theo quy tắc phạm vi đã thống nhất. Căn cứ đồng thuận là xác nhận trực tiếp của người dùng về trao đổi ngoài GitHub.
- Pilot CPU FP32, batch 8, Adam lr 0.001, 5 epoch, seed 42, 0 worker. Margin 0.9/0.1/0.5. Best theo validation all-label accuracy, hòa giữ best cũ. Notebook chạy đủ 5 epoch, không early stopping. Nội dung JSON của config thực thi khớp bản locked; định dạng byte khác với JSON export. Trạng thái đề xuất trong config lịch sử giữ nguyên.
- SHA bundle `4bacd70975ecf84165f5f8e7450d93123e57dae2ce2968d1f4bbdf129b714928`. Fingerprint kết hợp hai manifest `67370aafc09fd7a8da80d2a7ccd4b0a90789fed9d565bc4b19a5c3f21dd6223a`. [Metadata khóa](pilot/data-lock/lock-metadata.json) · [Audit máy đọc](pilot/audit-summary.json)

## Smoke và small-batch overfit

Cả hai runtime cho input [8,1,36,36], capsule [8,65,16], scores [8,65]. Hàm smoke ghi gradient hữu hạn, khác 0 và có cập nhật ở cả 5 tensor tham số; validation giữ nguyên state. Batch gồm 8 lớp khác nhau với thứ tự `train-01-08`, `train-00-07`, `train-26-17`, `train-19-02`, `train-17-18`, `train-61-13`, `train-10-02`, `train-64-06`, quota 2/4/2, seed 42. History mỗi runtime có đủ 150 bước và accuracy cuối là 100%.

| Runtime | Loss đầu | Loss cuối | Overfit (giây) |
| --- | ---: | ---: | ---: |
| resume-epoch-2-5 | 0.8099915981292725 | 6.845925781817641e-06 | 47.271846787 |
| epoch-1 | 0.8099915981292725 | 6.846101314295083e-06 | 81.868765498 |

[History overfit epoch 1](pilot/epoch-1/small_batch_overfit.json) · [History overfit runtime resume](pilot/resume-epoch-2-5/small_batch_overfit.json)

## Training và validation

Các giá trị dưới đây lấy từ CSV gốc; hai cột accuracy là tỷ lệ trong [0,1].

| Epoch | Train loss | Val loss | Train accuracy | Val accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6863899278640747 | 0.6574435028663048 | 0.013076923076923076 | 0.024615384615384615 |
| 2 | 0.6348984212141771 | 0.6254251997287457 | 0.057692307692307696 | 0.07384615384615385 |
| 3 | 0.6018675312629113 | 0.5911017194161048 | 0.10538461538461538 | 0.13230769230769232 |
| 4 | 0.5448499453984774 | 0.5654299057446993 | 0.19692307692307692 | 0.1753846153846154 |
| 5 | 0.4795509721682622 | 0.5597886299169981 | 0.34 | 0.20923076923076922 |

Train loss và validation loss giảm qua cả 5 epoch; accuracy của cả hai tăng. Best là epoch 5 với validation accuracy **20,92%**. Chênh lệch accuracy ở epoch 5 khoảng **13,08 điểm phần trăm**, tăng so với epoch đầu. Validation loss vẫn giảm, nên chưa đủ căn cứ kết luận overfitting. Accuracy validation còn thấp cho triển khai thực tế. Pilot xác minh pipeline và checkpoint; chưa chạy test. [CSV đầy đủ](pilot/resume-epoch-2-5/training_history.csv) · [Learning curves](pilot/resume-epoch-2-5/learning_curves.png)

## Checkpoint và resume

Evidence runtime mới xác nhận weights, Adam và metadata được khôi phục từ epoch 1; resume bắt đầu epoch 2, history liên tục đến epoch 5, weights tiếp tục cập nhật và best tăng. SHA best cũ trong restore và resume khớp metadata epoch 1; SHA best mới khớp metadata epoch 5. Chỉ đối chiếu JSON, vì chưa kiểm tra binary checkpoint. Kết quả xác minh resume ở ranh giới epoch; chưa kiểm tương đương từng bit với train liên tục. Cả 5 epoch pilot đều cải thiện. Hành vi giữ best khi hòa được kiểm riêng bằng `test_smoke_and_resume_with_capsnet` và regression runner.

| Epoch | Artifact | SHA-256 từ metadata |
| ---: | --- | --- |
| 5 | best.pt | `315b6f63305f2f98f2398ba9eeac6110613fa0720c55314e5ec6c3f136070013` |
| 5 | last.pt | `477c0aac070f084aef25d945bc44228d32cb5e7988c31cda9294c908d62da224` |
| 1 | best.pt | `6f0b7b95e42634ab247971f4c8fd1728c24e76ae10596e772e801262e3d462ca` |
| 1 | last.pt | `c4fe5d4e2691b5b16c8c1c17aaad22de9b09a21ca33d3c4b6f0ba1ed654f276f` |

[Restore preflight](pilot/resume-epoch-2-5/restore_preflight.json) · [Resume](pilot/resume-epoch-2-5/resume_verification.json)

## Benchmark và kiểm thử

| Runtime | Fit (giây) | Peak RSS toàn tiến trình (byte) |
| --- | ---: | ---: |
| resume-epoch-2-5 | 185.946779502 | 946393088 |
| epoch-1 | 86.613219322 | 704946176 |

Hai runtime dùng Linux Colab, 2 CPU logic, CPython 3.13.18, PyTorch 2.14.1+cpu. VRAM không áp dụng. Fit và overfit là thời gian riêng; không có tổng thời gian notebook. Regression local mới **137/137 PASS**, 0 FAIL/ERROR/SKIP, exit code 0, trên Windows, Python 3.13.15, PyTorch 2.14.1+cpu. Có unit tests cho engine/runner/checkpoint/selection và integration CapsNet/Margin Loss chính thức. CI của SHA thực nghiệm chạy `test_training_*.py`, 26/26 PASS ở cả hai event. [Regression](final-verification/unittest-full.log) · [CI push](https://github.com/doonipon/Overlapping-digit-recognition/actions/runs/45412418367) · [CI PR](https://github.com/doonipon/Overlapping-digit-recognition/actions/runs/45412437982)

## Notebook chia sẻ và cổng nghiệm thu

Notebook đã làm sạch do người dùng chọn được sao chép nguyên byte, SHA-256 `e7f1852343fe46b83939afc1cef3c9ee1911af5c738331637824a6f235abfdcd`, đúng 6 code và 6 Markdown. Cú pháp và PNG inline hợp lệ. Output dataset và overfit khớp các kết quả tương ứng trong ZIP. PNG inline và PNG export có độ phân giải khác nhau; giữ nguyên cả hai. Kiểm tra source, output và metadata không phát hiện token, email hoặc link cá nhân theo các mẫu rà soát đã dùng. Notebook chia sẻ phục vụ đọc kết quả. Dùng notebook gốc ở source commit để tái lập. [Notebook chia sẻ](pilot/notebooks/P04_pilot_results_sanitized.ipynb)

| Issue #19 | Trạng thái |
| --- | --- |
| CapsNet, Margin Loss, config và train/val | PASS source và pilot |
| Smoke, gradient, overfit, leakage | PASS hai runtime và audit |
| Best/last, metadata, resume | PASS theo evidence runtime |
| Learning curves, thời gian và RAM | PASS evidence CPU |
| Full regression và CI liên quan | PASS đúng phạm vi |
| Thảo chạy độc lập và xác nhận kết quả | PENDING |
| Phương quyết định nghiệm thu | PENDING |

[Hướng dẫn reviewer tái lập](README.md)
