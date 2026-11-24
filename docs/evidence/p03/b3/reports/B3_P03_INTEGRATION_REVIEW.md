# B3 P03 Integration Verification

## 1. Scope and source commits

Kiểm thử biệt lập ngoài repository gốc. Không sửa implementation, không merge/cherry-pick, không commit/push/cập nhật PR. Tài khoản GitHub đọc tại pre-flight: TahoPhuong.

| Thành phần | Nguồn pin |
|---|---|
| P03 / PR #31 | 797a8dea8f78f5242350d2ca6d0922ad5f6580f5 |
| P04 Margin Loss / PR #30 | ac8508bb4ea26e367577677cc67c0b82f63d8aa2 |
| P04 Training Engine / PR #27 | 11ad54ac0435b707d8beca2b5bb61271abbaee12 |

Các HEAD thực tế trên GitHub khớp các SHA trên khi kiểm tra. PR31 Open/Draft, PR29 Closed, PR21/27/30 Open/Draft; Issue18 Open. Review COMMENTED của doonipon yêu cầu Colab P02 độc lập và smoke P03/P04; không có approval.

Workspace ban đầu lấy toàn bộ cây P03 bằng git archive, bổ sung nguyên bytes losses.py, configs/p04_pilot_v1.json, test_losses.py từ PR30; toàn bộ package training và ba test_training_* từ PR27. __init__.py training import runner/checkpoint nên cần trích xuất cả package. Không chỉ chép engine.py rồi giả lập dependencies.

Provenance từng file và SHA-256: source_provenance.json. Đã kiểm tra lại 22 file source sau tests, tất cả khớp. Không có source edits. Đây là bộ source ghép để kiểm thử, không phải một merge commit chính thức.

## 2. Environment

- CPython 3.13.12; PyTorch 2.13.0+cpu; Windows 11 (10.0.26200).
- Interpreter: .venv của repository hiện có, không cài/cập nhật dependency.
- CPU float32, seed42, 2 threads, micro-batch N=1.
- Pre-flight free physical memory khoảng 784 MiB trên tổng khoảng 11.7 GiB; đây là snapshot, không phải peak RSS.
- B3.2 started/completed timestamps và môi trường đầy đủ nằm trong logs/B3_2_Integration_Smoke.json.
- Không đo peak RAM, GPU hoặc CUDA. Không training dataset, không tạo checkpoint chính thức.

## 3. B3.1 Independent P02 Colab Forward

**READY FOR INDEPENDENT RUN / PENDING.**

Notebook: ../notebooks/B3_1_P03_Independent_Forward_Colab.ipynb.
Đủ 10 code cells, JSON/AST syntax PASS, outputs rỗng và execution_count=null. Evidence: ../logs/B3_Artifact_Validation.json.
Codex chưa chạy Colab, chưa truy cập Drive của Quỳnh Anh, chưa xác minh manifest/ảnh ở Drive. Không có evidence B3.1 PASS.

Notebook clone source vào thư mục Colab mới, pin SHA P03, mount Drive do người chạy cấp quyền; đọc manifest/PNG thật. Dùng validator và mapping P02 chính thức cùng phép float32/255 trong notebook P02. Không có PyTorch Dataset loader được export trong source pin, vì vậy notebook cung cấp adapter PNG chỉ đọc, không sửa dữ liệu. Có thể chọn sample_id batch cũ hoặc lựa theo labels bằng mapping; không hardcode class_ids thành kết quả mới. Kiểm tra pilot130 mẫu/65 lớp/hai mỗi lớp/train, ảnh L 36x36, uint8, range, hash manifest/PNG và class_ids. Không thay thiếu dữ liệu bằng random.

Forward eval/no_grad, hooks tháo trong finally; in đủ shape, dtype/device/finite, scores không âm và decode. Mọi lỗi trong bước chạy được lưu FAIL kèm traceback; cuối phiên xuất JSON mới, không ghi đè pilot. B3.1 chỉ PASS sau Quỳnh Anh chạy thật và bàn giao JSON/notebook có outputs; runner identity là tự khai báo trong evidence, cần reviewer xác nhận độc lập.

## 4. B3.2 P03–P04 Integration Smoke

**PASS** — thực thi thật, exit0, runtime bên trong script 9.433271 giây.
Nguồn input: torch.rand synthetic [1,1,36,36], class_id3 (test fixture, không phải dữ liệu P02). Model/loss/engine đều implementation thật. Mặc định MarginLoss m_plus=.9, m_minus=.1, lambda_=.5.

| Kiểm tra | Kết quả thực |
|---|---|
| Capsules | [1,65,16], CPU float32, finite |
| Scores | [1,65], finite, không âm |
| Manual scalar loss | 0.8099759221076965, finite, có graph |
| Input gradient L2 | 0.00001674383383942768, finite/nonzero |
| Manual gradients | 5/5 có, 5/5 finite, 5/5 nonzero; không missing |
| Manual tổng gradient L2 | 0.0018842876259415413 |
| Engine train | loss 0.8099901080131531, sample_count1 |
| Engine validation | loss 0.8099899888038635, sample_count1 |
| Engine gradients | 5/5 có/finite/nonzero, tổng L2 0.0009628967094935105 |
| Validation toàn state_dict | Hash trước/sau khớp, không cập nhật |
| Loss input qua engine | [1,65] đúng một lần mỗi train/validation |

Max abs delta sau SGD:
- Manual Conv1: 1.0281801223754883e-6; Conv2: 1.8887221813201904e-6; DigitCaps: 4.027038812637329e-6.
- Engine Conv1: 6.631016731262207e-7; Conv2: 1.0807998478412628e-6; DigitCaps: 1.903623342514038e-6.

Model engine được khởi tạo mới, độc lập với test thủ công. optimizer SGD lr=.1. Truyền trực tiếp capsule_lengths thật và MarginLoss thật; hook chỉ quan sát scores, không thay tensor. all_label_accuracy train/val do engine trả về đều0 trên một mẫu synthetic, chỉ kiểm tra miền [0,1], không phải đánh giá accuracy model.

Evidence: ../logs/B3_2_Integration_Smoke.log và .json. JSON có exact command, gradient theo parameter, delta từng weight và hashes source được kiểm tra bằng script.

## 5. Unit/Regression Tests

Full suite trên workspace P03+P04: **123/123 PASS**, failures0/errors0/skipped0, exit0. Runtime toàn tiến trình45.7821855s; unittest báo34.671s. Evidence: ../logs/B3_Regression_WithGit.log và .json.

123 = 97 tests P03/nền + 11 loss tests + 15 training/checkpoint/runner tests. Các tests P04 gốc có fake fixtures để kiểm tra riêng engine; không dùng chúng thay cho smoke tích hợp thật ở mục4. Tests checkpoint tạo dữ liệu fixture tạm trong hệ thống và tự dọn, không tạo checkpoint huấn luyện chính thức.

Lượt đầu giữ nguyên tại B3_Regression.log/.json: 123 tests, failures3/errors6/skipped0, exit1; nguyên nhân bản git archive không có .git, tests mapping checkout/Colab phụ thuộc lịch sử Git và clone ROOT thất bại. Đã bổ sung bản clone metadata Git riêng vào workspace ngoài repo, đặt core.bare=false và read-tree HEAD chỉ ở workspace; không sửa source/test/expectations. Sau sửa đóng gói, chạy lại toàn bộ và PASS. Không xóa/ghi đè log đầu. Các lỗi đầu là lỗi thực thi thật do môi trường đóng gói, không bị che giấu.

## 6. Limitations

- Chưa có log độc lập Quỳnh Anh/P02 Colab: B3.1 PENDING.
- Chưa GPU/mixed precision toàn CapsNet.
- Không training dataset, không checkpoint P04 chính thức, không đo accuracy.
- Local PASS không phải CI PASS, chưa có reviewer approval.
- Notebook mới chỉ kiểm tra structure/cú pháp, chưa kiểm chứng runtime Colab/Drive/network.
- Evidence chứa đường dẫn workspace local trong command để tái lập; rà soát và chỉ chia sẻ phần phù hợp, không upload dữ liệu hoặc credential.
- Snapshot GitHub không chứng minh trạng thái sẽ không thay đổi sau thời điểm đọc.

## 7. Reproduction Instructions

Xem ../README_B3.md và scripts/B3_2_P03_P04_Integration_Smoke.py.

Workspace gốc đã chuẩn bị đủ source. Từ repo gốc dùng .venv Python -B -X utf8 chạy script smoke với --result đường dẫn JSON mới. CWD không ảnh hưởng vì script tự dùng workspace/src. Log mới nên capture subprocess stdout/stderr bytes bằng open('xb'); không ghi đè evidence cũ.

Lệnh full suite và PYTHONPATH chính xác được lưu trong B3_Regression_WithGit.json. Nó tương đương unittest discover -s tests -p test_*.py -v sau torch.set_num_threads(2). CWD phải workspace, PYTHONPATH=workspace/src và PYTHONDONTWRITEBYTECODE=1.

Tái dựng workspace mới bằng scripts/Prepare_B3_Workspace.py --source-repo <repo/URL> --destination <thư mục chưa tồn tại>. Script clone vào nơi mới, checkout detached P03 rồi bổ sung nguyên bytes các file P04 pin; không sửa source repo. Chép bộ scripts/reports provenance bên cạnh workspace mới nếu di chuyển cả gói. Không merge/cherry-pick.

## 8. Acceptance Checklist

- [x] Pin ba source thật, kiểm tra import/hash.
- [x] Notebook B3.1 và hướng dẫn độc lập hoàn chỉnh.
- [ ] Quỳnh Anh chạy Colab/P02 thật và bàn giao logs.
- [x] Real CapsNet → capsule_lengths → MarginLoss → backward → SGD PASS.
- [x] train_one_epoch và validate_one_epoch thật PASS.
- [x] Hồi quy123 tests PASS sau sửa metadata workspace, log lỗi ban đầu giữ nguyên.
- [x] Báo cáo/comment draft chuẩn bị, chưa đăng.
- [ ] Người dùng review nội dung comment cuối.
- [ ] Minh Phương re-review/approve.

## 9. Final Status

**PARTIAL** toàn B3: B3.2 PASS; B3.1 READY FOR INDEPENDENT RUN; B3.3 đã chuẩn bị báo cáo/comment draft nhưng thiếu evidence B3.1 và duyệt comment nên chưa PASS. Không tự nhận P03 nghiệm thu, không đăng comment hoặc sửa PR.
