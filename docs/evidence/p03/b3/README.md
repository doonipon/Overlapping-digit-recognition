# Evidence B3 — P03 CapsNet

Gói này đưa evidence lên PR #31 để review trực tiếp. **PASS theo evidence được cung cấp không đồng nghĩa P03 đã nghiệm thu hoặc reviewer đã approve.** Không chạy lại Colab, smoke hoặc tests trong lượt publish này.

## Kết quả và cách xem

1. [Báo cáo tổng hợp mới](B3_FINAL_REPORT.md): nguồn, số liệu, tính toàn vẹn, giới hạn.
2. [Notebook Colab có outputs](notebooks/B3_1_Forward_EXECUTED.ipynb) và [JSON B3.1](results/B3_1_Colab_Evidence.json): P02 thật, input [4,1,36,36], capsules [4,65,16], scores [4,65], CPU float32, finite PASS.
3. [Smoke JSON](results/B3_2_Integration_Smoke.json) và [log](results/B3_2_Integration_Smoke.log): CapsNet + MarginLoss + training engine thật với input **synthetic**, CPU float32, forward/backward/optimizer/train/validation PASS.
4. [Regression JSON](results/B3_Regression_WithGit.json) và [log](results/B3_Regression_WithGit.log): **123/123 PASS**, exit0, không failure/error/skip.
5. [Source provenance](results/source_provenance.json): commit/hash từng module; [manifest publish](PUBLISH_MANIFEST.json): hash bản gốc và bản publish.
6. [Addendum sau Colab](reports/B3_Review_Addendum.md). [Báo cáo ban đầu](reports/B3_P03_INTEGRATION_REVIEW.md) là tài liệu lịch sử trước Colab, còn ghi PENDING; đọc báo cáo mới ở mục1 để biết trạng thái hiện tại.

## Nguồn pin

| Thành phần | SHA |
|---|---|
| P03 / PR #31 | 797a8dea8f78f5242350d2ca6d0922ad5f6580f5 |
| MarginLoss / PR #30 | ac8508bb4ea26e367577677cc67c0b82f63d8aa2 |
| Engine / PR #27 | 11ad54ac0435b707d8beca2b5bb61271abbaee12 |

Evidence kiểm thử source P03 ở SHA trên, trước commit docs evidence. Commit publish không sửa source/tests.

## B3.1 và tính độc lập

Notebook có outputs tại10 code cells; JSON riêng khớp object JSON in ở cell cuối. Runner tự khai báo QuynhAnh17122006; không xác thực danh tính độc lập. Bản export có execution_count=null, nên không dùng nó chứng minh thứ tự thực thi. So với notebook chuẩn bị, code chỉ đổi manifest.jsonl thành manifest_pilot.jsonl ở cell4; ngoài ra bản publish thay đường dẫn Drive riêng bằng placeholder, không thay kết quả.

Pilot theo evidence:130 mẫu,65 lớp,2 mẫu/lớp, train. Bốn sample_id6/116/76/120, class_ids3/37/42/50. label_status của bốn record vẫn pending; bài này chỉ kiểm tra forward kỹ thuật, không nghiệm thu nhãn hoặc accuracy. Python3.13.18, PyTorch2.14.1+cpu, CPU. Không truy cập lại Drive hoặc tái kiểm chứng byte ảnh/manifest từ Drive trong lượt publish; giữ nguyên hash do notebook ghi nhận.

## B3.2 và hồi quy

Windows, CPython3.13.12, PyTorch2.13.0+cpu, seed42, batch1 synthetic. Không dùng synthetic thay cho P02 thật ở B3.1.

Lượt hồi quy đầu: [log](results/B3_Regression_Initial.log), [JSON](results/B3_Regression_Initial.json), failures3/errors6 do workspace export thiếu metadata Git. Bổ sung metadata trong workspace biệt lập, không sửa source/tests; sau đó123 tests PASS. Giữ cả hai lượt để reviewer đối chiếu.

## Tái lập smoke

Đây là gói evidence, không chứa workspace/source/dependency/checkpoint. Không chạy script trực tiếp rồi giả định đã có module P04 trong branch P03.

1. Chọn một thư mục làm việc mới ngoài repo. Đặt hai [scripts](scripts/B3_2_Integration_Smoke.py) và [Prepare_B3_Workspace.py](scripts/Prepare_B3_Workspace.py) trong scripts/ của thư mục đó.
2. Tạo reports/, logs/; chép source_provenance.json từ results/ vào reports/.
3. Dùng Python có PyTorch tương thích, chạy Prepare_B3_Workspace.py --source-repo https://github.com/doonipon/Overlapping-digit-recognition.git --destination <THU_MUC_MOI>/workspace. Script clone riêng, pin các SHA và chép file P04 nguyên bản; không merge/cherry-pick vào repo gốc.
4. Chạy python -B -X utf8 <THU_MUC_MOI>/scripts/B3_2_Integration_Smoke.py --result <THU_MUC_MOI>/logs/smoke_NEW.json. Tên output phải chưa tồn tại.
5. Muốn hồi quy: CWD=workspace, PYTHONPATH=workspace/src, PYTHONDONTWRITEBYTECODE=1. Chạy unittest discover -s tests -p test_*.py -v, với torch.set_num_threads(2) như command ghi trong JSON hồi quy.

Script smoke được chép nguyên source đã chạy; tên file publish được rút gọn nhưng logic không đổi. Các token <B3_EVIDENCE_ROOT>/<REPOSITORY_ROOT> trong log là đường dẫn đã lược bỏ vì riêng tư; thay bằng đường dẫn thực khi tái lập.

## Bảo mật và giới hạn

Bản publish lược bỏ đường dẫn máy/Drive riêng; evidence gốc không sửa. PUBLISH_MANIFEST.json ghi phép thay, SHA-256 trước/sau. Không thay loss, gradient, shape, SHA nguồn, timestamp, kết quả, hash manifest/ảnh hoặc runner. Không upload ZIP, workspace, dữ liệu P02, ảnh cá nhân, credential hoặc checkpoint.

Chưa xác minh GPU/mixed precision toàn CapsNet, chưa training dataset hoặc đo accuracy, chưa có reviewer approval. Giữ PR Draft; chờ Minh Phương re-review. Comment chỉ được soạn riêng, chưa đăng.

Định dạng bản publish: chuẩn hóa xuống dòng LF; bỏ ba khoảng trắng cuối dòng trong log hồi quy lỗi đầu để staged whitespace check sạch. Nội dung số liệu/traceback và evidence nguồn không đổi.
