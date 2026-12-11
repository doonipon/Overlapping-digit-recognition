# Đánh giá thực nghiệm cuối cùng của CapsNet

Ngày 06/12/2026. E2 là E2-E, run e2e-120k-run01. Checkpoint và cấu hình được khóa trước khi đánh giá.

## Kết quả chung

| Tập | Mô hình | N | Đúng / sai toàn nhãn | All-label | Đúng / sai số lượng | Digit-count | Lỗi xử lý |
|---|---|---:|---:|---:|---:|---:|---:|
| Synthetic validation | E0 | 3250 | 1982 / 1268 | 60.98% | 3129 / 121 | 96.28% | 0 |
| Synthetic validation | E1 | 3250 | 1659 / 1591 | 51.05% | 3073 / 177 | 94.55% | 0 |
| Synthetic validation | E2 | 3250 | 1864 / 1386 | 57.35% | 3149 / 101 | 96.89% | 0 |
| Real-dev QA/PH | E0 | 100 | 40 / 60 | 40.00% | 71 / 29 | 71.00% | 0 |
| Real-dev QA/PH | E1 | 100 | 50 / 50 | 50.00% | 76 / 24 | 76.00% | 0 |
| Real-dev QA/PH | E2 | 100 | 50 / 50 | 50.00% | 74 / 26 | 74.00% | 0 |
| Synthetic test | E0 | 3250 | 1959 / 1291 | 60.28% | 3118 / 132 | 95.94% | 0 |
| Synthetic test | E1 | 3250 | 1591 / 1659 | 48.95% | 3068 / 182 | 94.40% | 0 |
| Synthetic test | E2 | 3250 | 1773 / 1477 | 54.55% | 3147 / 103 | 96.83% | 0 |
| Real-test TH | E0 | 50 | 11 / 39 | 22.00% | 36 / 14 | 72.00% | 0 |
| Real-test TH | E1 | 50 | 17 / 33 | 34.00% | 37 / 13 | 74.00% | 0 |
| Real-test TH | E2 | 50 | 19 / 31 | 38.00% | 37 / 13 | 74.00% | 0 |

## Theo nhóm chữ số và mức chồng lấn

Mỗi ô ghi số mẫu đúng toàn nhãn / số mẫu đúng số lượng. Mẫu số là cột N.

| Tập | Nhóm | N | E0 | E1 | E2 |
|---|---|---:|---:|---:|---:|
| Synthetic validation | Một chữ số | 500 | 444 / 468 | 434 / 444 | 447 / 456 |
| Synthetic validation | Hai chữ số khác nhau | 2250 | 1205 / 2187 | 947 / 2178 | 1078 / 2220 |
| Synthetic validation | Hai chữ số giống nhau | 500 | 333 / 474 | 278 / 451 | 339 / 473 |
| Synthetic validation | Không chồng | 14 | 12 / 13 | 13 / 14 | 13 / 14 |
| Synthetic validation | Chồng ít | 95 | 55 / 94 | 68 / 95 | 66 / 95 |
| Synthetic validation | Chồng vừa | 977 | 570 / 959 | 514 / 970 | 540 / 972 |
| Synthetic validation | Chồng nhiều | 1664 | 901 / 1595 | 630 / 1550 | 798 / 1612 |
| Real-dev QA/PH | Một chữ số | 33 | 23 / 26 | 11 / 11 | 8 / 8 |
| Real-dev QA/PH | Hai chữ số khác nhau | 33 | 6 / 21 | 15 / 32 | 16 / 32 |
| Real-dev QA/PH | Hai chữ số giống nhau | 34 | 11 / 24 | 24 / 33 | 26 / 34 |
| Synthetic test | Một chữ số | 500 | 448 / 462 | 428 / 436 | 454 / 461 |
| Synthetic test | Hai chữ số khác nhau | 2250 | 1204 / 2196 | 901 / 2186 | 1007 / 2221 |
| Synthetic test | Hai chữ số giống nhau | 500 | 307 / 460 | 262 / 446 | 312 / 465 |
| Synthetic test | Không chồng | 16 | 12 / 16 | 14 / 16 | 13 / 16 |
| Synthetic test | Chồng ít | 72 | 37 / 72 | 42 / 71 | 43 / 72 |
| Synthetic test | Chồng vừa | 920 | 524 / 910 | 441 / 914 | 507 / 919 |
| Synthetic test | Chồng nhiều | 1742 | 938 / 1658 | 666 / 1631 | 756 / 1679 |
| Real-test TH | Một chữ số | 17 | 2 / 5 | 4 / 4 | 4 / 4 |
| Real-test TH | Hai chữ số khác nhau | 17 | 4 / 15 | 6 / 17 | 8 / 17 |
| Real-test TH | Hai chữ số giống nhau | 16 | 5 / 16 | 7 / 16 | 7 / 16 |

Overlap synthetic dùng mask nét và bốn mức theo DATA.md. Hai tập ảnh thật thiếu mask nguồn nên không chia theo overlap.

## Checkpoint, dữ liệu và phương pháp

| Mô hình | Run ID | Epoch best | SHA-256 |
|---|---|---:|---|
| E0 | experiment-32500-val3250-test3250-wd-es-v1 | 5 | 71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553 |
| E1 | e1-120k-20261204-run01 | 11 | b43725fba02f6ceb2237c691c8937f7395fa639ed3b1ba45620f37beae4556f5 |
| E2 | e2e-120k-run01 | 25 | 6f22e811455e6ff96898a66547443d50a4ff0798ed7b3b1a2a05abf91b4e3166 |

Nạp strict bằng weights_only=True. CPU FP32, một ảnh mỗi lần, P06-B, argmax 65 lớp. Synthetic dùng PNG L 36×36 chia 255; ảnh Paint dùng P06-A global real-v2. Lỗi xử lý luôn nằm trong mẫu số của cả hai metric.

- ZIP E0, lock, registry, manifest và từng ảnh đánh giá được kiểm checksum. Registry có 54.000 train, 6.000 validation và 10.000 test. Manifest E0 chia 32.500/3.250/3.250. Toàn bộ 120.000 bản ghi train E1/E2 khớp SHA Manifest và source ID thuộc train.
- Kiểm tra giao source ID, hash PNG theo lock và hash pixel gốc trong MNIST IDX. Không phát hiện giao ở các tập qua cổng. MNIST thiếu writer ID để xác minh writer-disjoint, và hash chính xác không loại trừ ảnh gần trùng.
- Real-dev gồm 50 QA và 50 PH; real-test gồm 50 TH. Lock, manifest và SHA ảnh khớp. Cả 400 bản ghi chọn preprocessing đều thuộc QA/PH. Test TH chỉ có một source group, hạn chế khái quát hóa.
- Giữ nguyên checkpoint, tiền xử lý và mapping khi mở hai tập test. Không train lại, tuning hoặc chọn checkpoint dựa trên test.

## Đối chiếu với kết quả trước

| Tập | Mô hình | Toàn nhãn cũ → mới | Số lượng cũ → mới | Dự đoán thay đổi |
|---|---|---:|---:|---:|
| Synthetic validation | E0 | 1982 → 1982 | 3129 → 3129 | 0 |
| Synthetic validation | E1 | 1659 → 1659 | 3073 → 3073 | 0 |
| Synthetic validation | E2 | 1864 → 1864 | 3149 → 3149 | 0 |
| Real-dev QA/PH | E0 | 40 → 40 | 71 → 71 | 0 |
| Real-dev QA/PH | E1 | 50 → 50 | 76 → 76 | 0 |
| Real-dev QA/PH | E2 | 50 → 50 | 74 → 74 | 0 |

E0 trên synthetic validation tái lập 1.982/3.250, tức 60,98%. Tài liệu E1 ghi 59,98% từng xuất hiện trong trao đổi cũ; số đó không khớp checkpoint và validation đã khóa.

Baseline E1 trên real-dev khớp 100/100 dự đoán cũ. E1 TTA (54% / 78%), ngưỡng OOF (57% / 82%) và tổ hợp (61% / 83%) là thí nghiệm riêng trên real-dev.

## Lịch sử E2 và giới hạn artifact

Đủ 30 epoch trong history đã khóa. Best epoch 25 theo synthetic validation all-label. Checkpoint cuối là epoch 30. Train loss, train all-label và validation all-label có đủ 30 điểm. History không lưu validation loss. Các điểm bên dưới được tính lại từ checkpoint thật và E0 validation bằng Margin Loss CPU FP32:
- Epoch 21 — 0.33221159.
- Epoch 25 — 0.33267736.
- Epoch 30 — 0.33151829.

Các epoch thiếu checkpoint đã xác minh được để trống. Owner báo upload/read-back Kaggle cuối cùng PASS; final ZIP không có receipt để tái xác minh remote.

## Phân tích kết quả

- Synthetic validation — E0 đứng đầu theo all-label (60.98%).
- Real-dev QA/PH — E1 và E2 đứng đầu theo all-label (50.00%).
- Synthetic test — E0 đứng đầu theo all-label (60.28%).
- Real-test TH — E2 đứng đầu theo all-label (38.00%).

| Tập | So với | Chỉ E2 đúng | Chỉ mô hình so sánh đúng |
|---|---|---:|---:|
| Synthetic validation | E0 | 482 | 600 |
| Synthetic validation | E1 | 518 | 313 |
| Real-dev QA/PH | E0 | 29 | 19 |
| Real-dev QA/PH | E1 | 12 | 12 |
| Synthetic test | E0 | 446 | 632 |
| Synthetic test | E1 | 514 | 332 |
| Real-test TH | E0 | 13 | 5 |
| Real-test TH | E1 | 6 | 4 |

Cả 3.250 ảnh validation trong packed dataset của E2 khớp pixel và class ID với PNG/Manifest E0. Kiểm tra pixel RGB sau giải mã cũng không phát hiện ảnh trùng giữa real-dev và real-test.

## Thời gian inference

Đo predict_request trên một ảnh, gồm model và giải mã. Không tính I/O, hash hoặc preprocessing.

| Tập | Model | Median ms | P95 ms |
|---|---|---:|---:|
| Synthetic validation | E0 | 12.81 | 19.77 |
| Synthetic validation | E1 | 14.15 | 21.24 |
| Synthetic validation | E2 | 12.94 | 19.62 |
| Real-dev QA/PH | E0 | 14.99 | 24.43 |
| Real-dev QA/PH | E1 | 16.92 | 27.54 |
| Real-dev QA/PH | E2 | 15.06 | 23.30 |
| Synthetic test | E0 | 12.99 | 19.94 |
| Synthetic test | E1 | 14.46 | 21.62 |
| Synthetic test | E2 | 13.05 | 19.97 |
| Real-test TH | E0 | 13.38 | 18.47 |
| Real-test TH | E1 | 15.21 | 22.28 |
| Real-test TH | E2 | 11.84 | 17.36 |

## Evidence

- Prediction CSV v1 riêng từng mô hình và tập. csv-verification.json đếm lại độc lập từ CSV. metrics.csv và metrics.json chứa nhóm, overlap, latency và ma trận.
- Index trong errors/ ghi 20 ảnh lỗi đầu tiên theo sample_id cho mỗi tập. Ảnh gốc nằm trong bộ evidence riêng. Hình 2×3 chính thức lấy một lỗi đầu tiên cho mỗi nhóm chữ số trên từng tập test, theo figure-metadata.json.
- Ba hình chính thức nằm trong report_figures/. Mỗi hình có PDF và PNG 300 DPI. SHA256SUMS dùng đường dẫn tương đối từ thư mục evidence cuối.

Python 3.12.16, PyTorch 2.15.0+cpu, 2 threads. Vòng đánh giá và xuất CSV mất 350.4 giây.
