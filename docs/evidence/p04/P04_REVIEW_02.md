# Review local P04 – PR #27

## Audit và phạm vi

HEAD local/remote `11ad54ac0435b707d8beca2b5bb61271abbaee12`. Main remote `e223883927bfaf3d3130d7121ae82617aad00705`. PR #17 và #31 đã đóng, P02/P03 có trên main. PR #27 và #30 đang mở. PR #30 vẫn ở SHA `ac8508bb4ea26e367577677cc67c0b82f63d8aa2` và mô tả PR giữ Draft. Issue #19 vẫn mở. Đã kiểm tra nội dung và comment PR #27, #30. Không có comment issue bổ sung ở hai PR tại lần đọc.

| Hạng mục | Hiện trạng | Vấn đề | Mức độ | Phương án |
| --- | --- | --- | --- | --- |
| Dataset/DataLoader và leakage | DONE local | Bundle có 130 ảnh chỉ thuộc train | Cao cho pilot | Tạo bundle source-first train/val theo đề xuất |
| Training/validation | DONE local | Cần regression lại sau tích hợp | Trung bình | Chạy full suite trên source chính thức |
| Checkpoint/resume | DONE local | Khác phiên chưa xác minh trên Drive | Trung bình | Chạy epoch 1 rồi resume runtime mới |
| CapsNet và Margin Loss | PARTIAL | CapsNet ở main, PR #30 chưa được chốt | Cao | Giữ source pin trong kiểm thử cách ly |
| Notebook | PARTIAL | Statically verified, chưa chạy Colab | Cao | Reviewer chạy nhóm 1–6 khi đủ điều kiện |
| Smoke P02, overfit, pilot, benchmark | BLOCKED | Thiếu source chính thức, bundle và config duyệt | Cao | Chờ các quyết định bên dưới |
| Review và triển khai Git | BLOCKED | Đang ở điểm duyệt thao tác stage | Cao | Duyệt riêng stage, commit, đồng bộ, push và cập nhật PR |

## Thay đổi vòng review

- R01 và R02. Thêm comment tại provenance/checkpoint/benchmark và assertion ngay khi restore. Kiểm tra model weights, Adam moments/step/parameter groups, epoch, history, best, metadata và nối lịch sử. Hash best tại thời điểm sau kiểm tra/khôi phục để phép so sánh sau training có cùng mốc.
- R03. Pilot đòi checkout sạch đúng SHA, lấy source từ Git blobs của chính commit và từ chối dependency tạm.
- R04. Báo rõ khi RUN_ID tồn tại, giữ nguyên thư mục cũ và hướng dẫn resume hoặc tạo run mới.
- R05. Ghi phiên bản Python, PyTorch, NumPy, Pillow, Matplotlib và CUDA/GPU thực tế khi Colab chạy. Không có manifest dependencies bắt buộc trong nhánh. Giữ PyTorch của runtime.
- Checkpoint. Chỉ tái tạo best khi dòng history của last xác nhận epoch đó đã lập best. Từ chối checkpoint khác run hoặc hỏng. Regression kiểm tra lỗi ghi last, lỗi ghi best và best khi accuracy hòa.
- Smoke xác minh dtype và xuất sample IDs/class IDs khi chạy với P02. Evidence lịch sử được giữ ở thư mục gốc P04. Evidence vòng này ở [local-review-02](local-review-02/verification.json).

## Acceptance matrix

| Hạng mục | Trạng thái | Evidence |
| --- | --- | --- |
| Dataset/DataLoader, source leakage | PASS local | Fixture dùng API P02 và regression P02 |
| Training và validation | PASS local | Full suite và smoke tensor fixture |
| CapsNet chính thức trong PR #27 | BLOCKED | Source P03 chạy cách ly từ `30366c3` |
| Margin Loss chính thức trong PR #27 | BLOCKED | Source PR #30 chạy cách ly từ `ac8508b` |
| Smoke P02, small-batch overfit, pilot | BLOCKED | Cần bundle và config đã duyệt |
| Best/last checkpoint | PASS local | Tests lỗi ghi, recovery, mismatch và giữ best khi hòa |
| Resume model, Adam, epoch/history | PASS cách ly | Assertion ngay trước epoch tiếp và sau khi tiếp tục |
| Notebook trên Colab | NOT VERIFIED | JSON và cú pháp chạy local |
| Learning curves, runtime/RAM/VRAM pilot | BLOCKED | Chờ run chính thức |
| Regression tests | Xem kết quả | [Local](local-review-02/unittest-local.log), [cách ly](local-review-02/unittest-isolated.log) |
| CI | NOT VERIFIED | Diff còn ở working tree |
| Comment/docstring, tài liệu và evidence local | PASS | Hướng dẫn P04 và log/metadata đã đối chiếu |
| Review độc lập và nghiệm thu | BLOCKED | Chờ @TahoPhuong và @doonipon |

## Phương án pilot đề xuất, chờ duyệt

- **Dữ liệu**. 1.300 train và 325 val, tương ứng 20 và 5 mẫu mỗi lớp. Mỗi split có tổng lần lượt 200/900/200 và 50/225/50 cho nhãn đơn/cặp khác/cặp lặp. Dùng source-first registry 54.000/6.000/10.000, seed 42, config `configs/mnist_generator_v1.json`. Hai nguồn trong một cặp lặp phải khác ID và cùng nhãn. Chỉ sinh train/val cho pilot. Giữ registry đầy đủ, test độc lập.
- **Xuất bundle**. Dùng `generate_synthetic_sample(..., split_registry=source_split_registry)`, lưu PNG grayscale, lấy `write_dataset_artifacts` để đóng gói manifest và config. Review montage và đối chiếu nhãn với MNIST nguồn trước khi chuyển mẫu đạt sang `verified`. Kiểm tra `prepare_datasets` và lưu SHA-256 của manifest, fingerprint registry, hash config và thống kê 65 lớp. Đề xuất thư mục Drive do nhóm cấp dưới `p04-pilot/bundle-v1`. PNG 36×36 và JSONL dự kiến khoảng 2–5 MiB, chưa đo, không gồm MNIST gốc.
- **Config**. PR #30 đề xuất CPU/FP32, batch 8, Adam 0.001, 5 epoch, seed 42, 0 worker. Dùng đúng config sau khi nhóm duyệt.
- **Overfit**. Đề xuất mẫu cố định chọn bằng seed 42 từ train, tối đa 8 ảnh, Adam 0.001 CPU/FP32, tối đa 150 bước, loss cuối không quá 0.15 và giảm so với ban đầu, all-label accuracy 100%. Notebook ghi sample IDs khi bundle đã khóa. Batch nhỏ giúp phát hiện lỗi gradient/nhãn. Dự trù 2–10 phút trên CPU Colab, chưa đo, cần hiệu chỉnh dự trù bằng smoke mà giữ nguyên tiêu chí nghiệm thu đã duyệt.

Sau khi chạy cell tạo registry của `notebooks/explore_data.ipynb`, có thể xuất đúng registry dùng lúc tạo bundle vào Drive bằng cell dưới đây. Sửa đường dẫn đến thư mục bundle đã duyệt.

```python
import json
from pathlib import Path

bundle_dir = Path("/content/drive/MyDrive/p04-pilot/bundle-v1")
with (bundle_dir / "source_split_registry.json").open("x", encoding="utf-8") as output_file:
    json.dump(source_split_registry, output_file)
```

## Phê duyệt Git và cập nhật PR

Đề xuất chỉ stage các path sau, mỗi file được ghi trong danh sách stage kèm gói review.

- Source `src/overlap_digits/training/{checkpoint,data,diagnostics,engine,runner}.py`.
- Tests `tests/{test_p04_integration,test_training_engine,test_training_runner}.py`.
- Notebook `notebooks/p04_training_colab.ipynb`, tài liệu `docs/P04_CODE_GUIDE.md` và evidence P04 đã kiểm tra.

Commit message đề xuất `feat(p04): verify checkpoint resume and gate the Colab pilot`.

Trước stage, giữ snapshot ZIP ngoài repo và đối chiếu status/HEAD. Stage theo danh sách đã review. Chờ duyệt riêng commit. Sau khi commit được duyệt và working tree sạch, đề xuất merge main vào branch PR #27 bằng Git merge khi source chính thức đã sẵn sàng và người dùng đã duyệt. Nếu có conflict ở module của thành viên khác, giữ hai phía và báo theo từng file trước khi chọn cách xử lý. Sau đồng bộ, chạy regression trên source tích hợp. Push và cập nhật PR cần phê duyệt riêng.

Bản nháp PR

> Đã bổ sung adapter dữ liệu P02, notebook Colab và kiểm tra resume trước epoch mới. Regression local và kiểm thử cách ly dùng CapsNet/Margin Loss đã có log. Pilot, report learning curves và xác minh resume Colab sẽ cập nhật khi nguồn và dữ liệu được duyệt. Nhờ @TahoPhuong chạy tái lập theo hướng dẫn evidence.

[Hướng dẫn reviewer](README.md)
