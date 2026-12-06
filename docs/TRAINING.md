# Huấn luyện và tái lập E0, E1, E2

Các run huấn luyện đã kết thúc. Chọn checkpoint theo synthetic validation all-label accuracy. Các tập test chỉ được mở trong lượt đánh giá cuối sau khi khóa checkpoint. Dùng đúng checkpoint, manifest, config và approval của từng run. Tạo run hoặc sink mới cho một thí nghiệm mới.

| Mô hình | Notebook chính | Dữ liệu và source |
|---|---|---|
| E0 | [P04 extended Colab](../notebooks/P04_extended_experiment_v1.ipynb) | ZIP E0 gốc, seed 42. Notebook lấy source Git ở commit `832bdb0c6e29f13576785b2aececb5a56be081de`. [Config, lịch sử 9 epoch và audit](evidence/p04/extended-experiment-v1/P04_E0_REPORT.md) |
| E1 | [Kaggle Windows Evidence](../experiments/e1/E1_Train_120k_Kaggle_Windows_Evidence.ipynb) | 120.000 PNG train, E0 validation, approval và source v15 đã khóa. Best epoch 11, history kết thúc epoch 15 |
| E2 | [Kaggle v9.2](../experiments/e2a/E2_Train_120k_Kaggle.ipynb) | Packed train E1 và validation E0, approval và source v9.2. Best 25, last 30; tên kỹ thuật `E2-E` |

## Dữ liệu và input Kaggle

- **E0** — giữ archive `dataset-39000-v1.zip` đã khóa và [cấu hình generator](../configs/mnist_generator_39000_v1.json). Manifest, source registry và SHA-256 nằm trong báo cáo và [audit cuối](evidence/final/provenance/data_audit.json). Notebook E0 chỉ đọc train và validation cho huấn luyện.
- **E1** — `python -m experiments.e1.full_generation --help` mô tả preflight, generation, journal và resume. Gắn đúng dataset đã COMPLETE, source v15, E0 validation và approval. `--generate` mới bắt đầu ghi dataset. Khi tái lập dataset mới, dùng thư mục output riêng. Cơ chế migration và fallback v2 giữ lineage và seed. [Cấu hình dữ liệu](../experiments/e1/config.json) · [Notebook benchmark T4](../experiments/e1/E1_T4_Benchmark.ipynb)
- **E2** — gắn packed data, approval và source v9.2 theo notebook. Các mảng đã khóa giữ pixel uint8, nhãn và thứ tự manifest. Sampler điều khiển phân bố theo nhóm và overlap; vẫn lấy 120.000 lượt/epoch với batch 8 và FP32. T4 benchmark dùng cổng 600 giây/epoch và ngân sách phiên 7.200 giây. [Config gốc](../experiments/e2a/variants/e2-e.json) · [Hướng dẫn resume v9.2](../experiments/e2a/V9_2_RESUME.md)

Notebook E2 được lưu nguyên bản để giữ SHA release. Nó đang ở chế độ resume đã từng dùng. Trước khi mở trên Kaggle để kiểm tra, đặt `RUN_TRAINING=False`, `RUN_CHECKPOINT_PREFLIGHT=False`, `RUN_GPU_BENCHMARK=False` và `GPU_QUOTA_CONFIRMED=False`. Chỉ bật các bước có quota hoặc ghi vào sink trong phiên được duyệt. Run chính thức đã xong, nên giữ nguyên checkpoint của run đó.

## Bản source và checkpoint

Xin owner cung cấp hai ZIP đã dùng qua kênh riêng. [Manifest v15](evidence/final/provenance/e1-v15-source-manifest.json) và [release v9.2](evidence/final/provenance/e2-v9.2-release.json) cho phép kiểm checksum. Dùng ZIP gốc hoặc payload giải nén đúng pin theo notebook. Builder trên nhánh tích hợp tạo bundle mới; SHA ZIP và source manifest của release cũ vẫn thuộc các bản đã lưu. Việc tái tạo chính xác môi trường CUDA chỉ được xác nhận khi có artifact và runtime tương ứng. Để tái lập dạng thư mục đã giải nén, chạy `python scripts/rebuild_experiment_payload.py e1-v15 output/e1-source` hoặc `python scripts/rebuild_experiment_payload.py e2-v9.2 output/e2-source`. Script kiểm từng file và giữ nguyên manifest; bản v15 áp dụng overlay lịch sử lên bản sao tạm.

E1 dùng Margin Loss và Adam, giữ E0 validation. E2 dùng Adam, learning rate ban đầu 0,0005, ReduceLROnPlateau và early stopping. `best.pt` chọn theo accuracy validation; `last.pt` lưu optimizer/RNG/scheduler và mốc resume. Source checkpoint loader v9.2 kiểm cả `run_id` và `code_commit` trước khi resume. [Cấu hình và lịch sử](evidence/final/training/) · [Checkpoint checksum](evidence/final/provenance/models.json)

Train loss và train/validation all-label accuracy của E2 có 30 điểm. History gốc thiếu validation loss. Ba điểm tính lại từ checkpoint thật ở epoch 21, 25 và 30 được giữ riêng trong evidence. Hình lịch sử chính chỉ trình bày Train Margin Loss và Train/Validation Accuracy.
