# P04 · Báo cáo triển khai PR #27

## Cập nhật sau pilot chính thức

**IMPLEMENTATION AND PILOT COMPLETE – PENDING INDEPENDENT REVIEW / ACCEPTANCE.** Hai runtime Colab CPU hoàn thành smoke, overfit, epoch 1 và resume epoch 2–5 trên source `832bdb0`. Best validation all-label accuracy **20,92% ở epoch 5**. Full regression local mới **137/137 PASS**; CI push và PR **26/26 PASS** mỗi lượt. Chi tiết thực nghiệm, nguồn, dữ liệu, checkpoint, giới hạn và checklist ở [audit pilot](P04_PILOT_AUDIT.md). Phần dưới được giữ làm lịch sử trước pilot.

## Repository và phụ thuộc

| Mục | Giá trị |
| --- | --- |
| Branch | `feat/p04-training-checkpoint` |
| HEAD local và remote lúc audit | `11ad54ac0435b707d8beca2b5bb61271abbaee12` |
| Merge base | `0e0b6cd231c99d2ab6ff3ea27c10118b41181289` |
| Main remote lúc audit | `e223883927bfaf3d3130d7121ae82617aad00705` |
| Working tree | Sạch lúc bắt đầu, hiện có thay đổi local. |
| P02 / PR #17 | API dữ liệu có trên branch. Pilot B3.1 trong repo chỉ có 130 dòng train. |
| P03 / PR #31 | CapsNet đã có trên main tại `30366c3`. Issue #18 đã đóng. Branch PR #27 còn thiếu các module model. |
| Margin Loss / PR #30 | PR mở, mô tả giữ Draft. HEAD remote là `ac8508b`. Config còn đề xuất, manifest train/val còn thiếu. |
| Issue #19 / PR #27 | Đang mở khi audit. Phạm vi local gồm training, checkpoint, notebook và evidence. |

Audit gồm README, PLAN, ARCHITECTURE, DATA, diff 18 commit của PR #27 và nội dung Issue #19, PR #17, #27, #30, #31 từ GitHub. Python local 3.13.15 và PyTorch 2.14.1+cpu. Notebook dùng PyTorch của runtime Colab, NumPy, Pillow và Matplotlib.

## Triển khai và tình trạng nghiệm thu

| Hạng mục | Implementation và lý do | Kết quả |
| --- | --- | --- |
| Đọc P02 | `training/data.py` dùng validator, audit và registry P02, đọc PNG theo từng manifest. | **PASS fixture**; train/val chính thức **BLOCKED** |
| Train/validation | `training/engine.py` kiểm tra dải ảnh, dùng một lần capsule lengths, cộng loss có trọng số. | **PASS local** |
| CapsNet và Margin Loss | `training/diagnostics.py`, `test_p04_integration.py`; dùng Git blobs P03 và PR #30 đã pin. | **PASS cách ly**; tích hợp chính thức **BLOCKED** |
| Best/last | `training/checkpoint.py` và `runner.py` lưu best epoch, history, xác thực metadata và tiếp tục từ epoch kế tiếp. | **PASS local**, gồm ngắt giữa hai lần ghi và best được giữ khi accuracy hòa |
| Resume CapsNet | Test khôi phục weights, Adam state, epoch, cập nhật weights tiếp và kiểm byte best. | **PASS cách ly** ở ranh giới epoch. Exact reproducibility **NOT VERIFIED** |
| Notebook | `notebooks/p04_training_colab.ipynb` cấu hình Drive, kiểm tra data, smoke/overfit, pilot, resume và xuất kết quả. | **PASS kiểm tra cấu trúc/cú pháp local**; Colab **NOT VERIFIED** |
| Small-batch overfit | Notebook dùng batch train cố định và yêu cầu ngưỡng đã chốt. | **BLOCKED**, thiếu train/val và tiêu chí đã duyệt |
| Pilot và learning curves | Notebook xuất CSV, PNG, checkpoint metadata kèm hash, runtime/RAM/VRAM. | **BLOCKED**, thiếu source tích hợp, dữ liệu và config |
| Hướng dẫn reviewer | Evidence index và hướng dẫn đọc code tiếng Việt. | Đã viết, chờ @TahoPhuong tái lập độc lập |

## Kết quả và giới hạn

- Smoke CPU/FP32 dùng tensor fixture batch 2, seed 42, nhãn 3 và 37. Shapes quan sát `[2,65,16]` và `[2,65]`. Cả năm tensor tham số có gradient hữu hạn, khác 0 và cập nhật sau Adam. Validation kiểm tra state bằng cùng fixture.
- Resume cách ly dùng nhãn validation fixture riêng. Kiểm tra accuracy hòa giữ nguyên bytes best, khôi phục đúng Adam và tiếp tục từ epoch 2.
- Pilot chính thức cần bundle P02 có train và val, source registry, config và ngưỡng overfit đã xác nhận. Chưa có training/validation history chính thức, learning curves, hash checkpoint pilot, benchmark Colab hoặc số RAM/VRAM pilot.

## Kiểm thử và evidence

| Chạy | Log |
| --- | --- |
| `python -B -m unittest discover -s tests -v` | [Regression local](logs/unittest-local.log) |
| `test_p04_integration.py` với P03/PR #30 từ Git object | [Kiểm thử cách ly](logs/unittest-isolated.log) |
| Môi trường, runtime và exit code, gồm `git diff --check` | [Environment](environment.json) |
| Provenance và SHA-256 của các file chạy | [Source provenance](source_provenance.json) |
| Loss, shape, gradient và thời gian smoke fixture | [Smoke fixture](smoke_fixture.json) |

Các kết quả trên chạy local. Trạng thái CI của diff hiện tại và kết quả Colab chưa được xác minh. Tài liệu PR #27 ghi workflow lịch sử 15/15 cho HEAD cũ.

## Review PR #27

Commit message đề xuất `feat(p04): add reproducible Colab training and checkpoint resume checks`.

Draft cập nhật PR

> Bổ sung adapter manifest P02 và notebook Colab dùng chung training engine. Last lưu lịch sử cùng best epoch, resume xác thực cặp checkpoint và bảo toàn best khi validation hòa. Đính kèm regression local và kiểm thử cách ly bằng CapsNet P03 và Margin Loss PR #30. Pilot MNIST và evidence Colab chờ config, bundle train/val và phương án tích hợp được duyệt. Nhờ @TahoPhuong dùng hướng dẫn tái lập để kiểm tra độc lập.

Phương án tích hợp đề xuất là đồng bộ main vào PR #27 sau khi nhóm duyệt, rồi dùng Margin Loss từ source chính thức sau khi PR #30 được chốt. Chốt bundle train/val, tiêu chí overfit và thiết bị cùng @doonipon trước khi bật pilot. [Hướng dẫn chạy lại](README.md)
