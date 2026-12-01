# P04 · Thực nghiệm bổ sung E0

E0 dùng CapsNet 65 lớp và Margin Loss chính thức để đo validation trên bộ synthetic mở rộng. Validation all-label accuracy tính lại là **60,98% (1.982/3.250)**. Digit-count accuracy là **96,28% (3.129/3.250)**. E0 là thực nghiệm riêng của P04 và đang chờ review độc lập. Pilot P04 và checkpoint chính thức giữ nguyên vai trò.

## Dataset và provenance

Dataset `p04-mnist-39000-v1` gồm 32.500 train, 3.250 validation và 3.250 test dự trữ. Mỗi lớp có 500/50/50 mẫu. Audit đọc và giải mã đủ 39.000 PNG xám 36×36, xác thực schema và mapping, xác minh 39.006 hash payload và combined Manifest hash. Registry source-first tách 54.000/6.000/10.000 source ID, không có giao giữa các split. Không thấy trùng sample ID, path, PNG hash hoặc hash pixel. Split test chỉ được đọc để kiểm tra tính toàn vẹn. Notebook và log ghi 0 test samples used. Lượt local không chạy test-set inference.

Source huấn luyện `832bdb0c6e29f13576785b2aececb5a56be081de`. 19 hash source khớp Git blobs, bao gồm mapping, CapsNet, engine và Margin Loss. Notebook Colab Cell 2 kiểm tra commit và source, Cell 4.2 dùng `inspect.getsource(runner.fit)`, chèn logic thử nghiệm và biên dịch trong namespace của runner. Bản `fit_early_stopping.py` lưu phần thân hàm đã tạo, phụ thuộc globals của runner và `_experiment_patience`. Diff với hàm gốc cho thấy thêm đếm epoch không cải thiện, in tiến độ và dừng. Adam nhận weight decay từ config trong notebook, và cả hai optimizer states xác nhận lr và decay. Mạng, Margin Loss, công thức validation và quy tắc chọn best giữ nguyên.

Run `experiment-32500-val3250-test3250-wd-es-v1`, session `session-j5pj4krp`, analysis `validation-analysis-_q7qrk1q`. ZIP evidence có 52 entry và đủ 51 payload đã hash, khớp bản training gốc byte theo byte. Manifest ghi không thiếu optional evidence. Notebook được cung cấp chưa lưu output Cell 8, nên hash export chỉ được đối chiếu trực tiếp với sidecar và giá trị công bố.

## Cấu hình và lịch sử

Adam, lr 0,001, weight decay 0,00001, batch 8, seed 42, FP32 CUDA, 0 worker, tối đa 20 epoch, patience 4, min delta 0. Best theo validation all-label accuracy với so sánh lớn hơn nghiêm ngặt, giữ best trước khi hòa. Epoch 6–9 đều không cải thiện best ở epoch 5 và dừng đúng sau bốn epoch.

Định danh công bố `p04-extended-experiment-v1/E0` tách khỏi ID `configs/p04_pilot_v1.json` ghi trong checkpoint. `original_config.json` giữ nguyên byte, SHA-256 `2b030b70e8b44f5b843f8b84a8dd8492aab166d6c2e8af83d4644ba5822691f5`. Sáu khác biệt so với config pilot ở source huấn luyện gồm train/val manifest, CUDA, 20 epoch, weight decay và block early stopping. Dataset E0 dùng generator config riêng theo manifest; trường generator config trong JSON kế thừa tên pilot. Không thay đổi registry config chính thức.

| Epoch | Train loss | Val loss | Train all-label | Val all-label |
|---:|---:|---:|---:|---:|
| 1 | 0.50606 | 0.42394 | 28.08% | 43.69% |
| 2 | 0.39707 | 0.38362 | 50.11% | 52.40% |
| 3 | 0.35526 | 0.36002 | 58.56% | 57.05% |
| 4 | 0.32482 | 0.35114 | 64.46% | 58.55% |
| 5 | 0.29904 | 0.33720 | 68.86% | 60.98% |
| 6 | 0.27485 | 0.33085 | 72.82% | 60.68% |
| 7 | 0.25147 | 0.33581 | 76.50% | 59.60% |
| 8 | 0.22706 | 0.33307 | 80.04% | 59.72% |
| 9 | 0.20332 | 0.32993 | 83.13% | 58.31% |

Generalization gap (train trừ validation) là 7,87 điểm phần trăm ở epoch 5 và 24,82 ở epoch 9. Xem [learning curves](learning_curves.png), [generalization gap](generalization_gap.png) và [training history](training_history.csv).

Log Colab ghi 688.13 giây, Tesla T4, CUDA 13.0, Python 3.13.16, PyTorch 2.14.1+cu130. Peak process RSS 2345.66 MiB. Peak CUDA allocated 236.82 MiB và reserved 288.00 MiB. Đây là số đo của run gốc.

## Phân tích validation

Trong 1.268 lỗi, 121 sai số lượng chữ số và 1.147 đúng số lượng nhưng sai nhãn. Đối chiếu CSV theo sample ID, true class ID và nhãn trong validation Manifest. Các bảng group, overlap, class, error type, confusion 65 lớp, confusion số chữ số và top confusion counts khớp tính lại. Chỉ mẫu đôi được đưa vào thống kê overlap.

| Nhóm hoặc overlap bin | N | All-label | Digit-count |
|---|---:|---:|---:|
| single | 500 | 88.80% | 93.60% |
| different | 2250 | 53.56% | 97.20% |
| repeated | 500 | 66.60% | 94.80% |
| none | 14 | 85.71% | 92.86% |
| low | 95 | 57.89% | 98.95% |
| medium | 977 | 58.34% | 98.16% |
| high | 1664 | 54.15% | 95.85% |

## Checkpoint và compatibility

| Artifact lưu ngoài Git | SHA-256 |
|---|---|
| dataset-39000-v1.zip | `21f24d11f8603d8e15c0af4b39342e57476cc4a3d0f52cdc7633575bd4d06868` |
| best.pt · epoch 5 | `71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553` |
| last.pt · epoch 9, best epoch 5 | `8ab62cadcfd177577a16f1c1fa3d0c34fa8128f0509fb5a79370e48f6d21937b` |

Checkpoint có trong ZIP training gốc. Cả hai khớp hash, epoch, metadata và loader chính thức `weights_only=True`, strict state dict. Input `[N,1,36,36]`, capsules `[N,65,16]` và lengths `[N,65]` hữu hạn. Inference validation CPU FP32 batch 8, hai thread, 33.78 giây, khớp 3250/3250 class IDs với CSV. Numeric logits chưa đối chiếu vì CSV chỉ lưu nhãn. P05 Prediction CSV pass round trip theo contract. P06-A PR #28 có tensor shape tương thích. Metadata ảnh thật khác `p04-png-v1`; validator yêu cầu metadata khớp chính xác. P06 end-to-end chưa chạy.

## Tái lập và giới hạn

Chuẩn bị dataset ZIP và ZIP training gốc ngoài Git. Mở notebook công bố từ repo đã có PyTorch, NumPy, Pillow và Jupyter, đặt đúng đường dẫn local, chạy phần validation hoặc dùng script trong gói review. Notebook này là bản tái lập validation xây từ kết quả audit và chỉ chứa hướng dẫn huấn luyện lại. Notebook Colab gốc giữ nguyên ngoài Git. Các đường dẫn Colab tuyệt đối trong hai summary được thay bằng tên checkpoint; nội dung config gốc và checkpoint không chỉnh sửa.

E0 dùng một seed 42 và chưa đánh giá ý nghĩa thống kê hoặc test accuracy. Dataset, GPU và cấu hình khác pilot nên không thể quy chênh lệch accuracy cho Weight Decay hoặc Early Stopping. Resume chưa được chạy; nếu thiếu RNG/DataLoader states thì không có bảo đảm tương đương từng bit. E0 chưa được chọn làm checkpoint chính thức. Công bố và lựa chọn checkpoint chờ người phụ trách sau review.

## Kết quả local và bàn giao

Baseline và full regression đều 170 PASS, 0 FAIL/ERROR/SKIP, exit 0. Kiểm tra notebook lần đầu thiếu nbformat. Lượt chạy lại dùng nbformat 5.11.1 từ thư mục dependency chỉ đọc, xác thực schema và chạy các cell. Accuracy của notebook trùng kết quả đã tính lại. Pip check PASS.

P06-A smoke dùng ảnh giả và source đúng HEAD PR #28. Preprocessing trả tensor float32 [1,36,36] hữu hạn. Loader chính thức từ chối metadata P06-A vì khác preprocessing PNG trong checkpoint. P06 end-to-end chưa chạy. Cần người phụ trách quyết định preprocessing và checkpoint cho P06 trước khi tích hợp.

Trạng thái **READY FOR REVIEW WITH LIMITATIONS**. Giới hạn gồm metadata P06, runtime/RAM/VRAM huấn luyện chỉ có trong log gốc, thiếu output Cell 8 và notebook công bố chỉ chạy validation. Notebook gốc và hướng dẫn hiện có phục vụ tái chạy huấn luyện riêng. Gửi reviewer ZIP kèm SHA-256 và cấp quyền đọc artifact E0 gốc nếu cần đối chiếu.
