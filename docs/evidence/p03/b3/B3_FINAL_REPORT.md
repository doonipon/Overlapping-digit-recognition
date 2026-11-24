# B3 — Báo cáo evidence để review PR #31

## Phạm vi

Xuất bản bản sao an toàn từ gói evidence người dùng cung cấp, không thực thi lại notebook/script, không sửa source hoặc tests. Các kết luận PASS dưới đây dựa trên log/evidence đã được đối chiếu; không coi là CI PASS hoặc nghiệm thu P03.

## Nguồn và tính toàn vẹn

- ZIP đầu vào SHA-256: 07308619b4f1b2eebb962af6e6920593ce53d52cc167d2f6e930c33709214b3f.
- CRC ZIP PASS; không path traversal, symlink hoặc duplicate entry.
-14 entries trong manifest B3 gốc và5 entries manifest addendum đều khớp bytes/SHA-256.
- B3.1 JSON object khớp chính xác JSON in tại cell10 notebook executed.
- Smoke .log parse thành JSON khớp smoke .json.
- Regression log khớp counts [123,0,0,0] và exit0 trong JSON.
- PUBLISH_MANIFEST.json liên kết hash file gốc với file publish; khác bytes do lược đường dẫn riêng được ghi rõ. Hash của bản publish không được gọi là hash gốc.

| Module | SHA kiểm thử |
|---|---|
| P03 / CapsNet | 797a8dea8f78f5242350d2ca6d0922ad5f6580f5 |
| P04 MarginLoss | ac8508bb4ea26e367577677cc67c0b82f63d8aa2 |
| P04 Engine | 11ad54ac0435b707d8beca2b5bb61271abbaee12 |

## B3.1 — PASS theo notebook/JSON cung cấp

- Runner tự khai báo QuynhAnh17122006; không xác thực danh tính độc lập.
- Notebook10 code cells đều có stream outputs, không error output; execution_count đều null nên không chứng minh thứ tự chạy.
- P02 thật theo evidence: manifest_pilot.jsonl;130 mẫu,65 lớp,2 mẫu/lớp, toàn train.
- Manifest SHA-256: fc0b0d4350d4bd88b3ef7fe741c312cf7813a6e3bd79712dd33f33187ea051ec.
- sample_id [6,116,76,120], class_ids [3,37,42,50].
- Input [4,1,36,36], float32, range [0,1]; Conv1 [4,64,28,28]; Conv2 [4,64,10,10]; PrimaryCaps [4,800,8]; votes [4,800,65,16]; capsules [4,65,16]; scores [4,65].
- Finite checks PASS; scores không âm.
- Python3.13.18, PyTorch2.14.1+cpu, Linux/CPU, CUDA false.
- Thời gian UTC bắt đầu 2026-11-23T17:58:21.130908+00:00, hoàn tất 2026-11-23T17:58:27.630415+00:00. Trường timestamp_local trong log cũng UTC; giữ nguyên, không gọi đó là giờ Việt Nam.
- Model chưa training; predictions không đánh giá accuracy.
- Bốn record vẫn label_status=pending. Forward smoke không thay thế QA nhãn.
- Không truy cập lại Drive/manifest/PNG trong lượt publish; tính xác thực nguồn chạy và byte dữ liệu bên ngoài chỉ được hỗ trợ bởi evidence cung cấp, không chứng nhận độc lập.

## B3.2 — PASS theo smoke log

Input synthetic batch1, seed42; CPU float32; CapsNet, capsule_lengths, MarginLoss và engine đều implementation thật. Không nhầm bài này với P02 Colab.

| Hạng mục | Kết quả |
|---|---|
| Output/scores | [1,65,16] / [1,65], finite |
| Manual loss | 0.8099759221076965 |
| Input gradient L2 | 0.00001674383383942768 |
| Gradients manual | 5/5 present, finite, nonzero |
| Gradients engine | 5/5 present, finite, nonzero |
| SGD | Conv1/Conv2/DigitCaps đều cập nhật |
| train_one_epoch | loss0.8099901080131531, sample_count1 |
| validate_one_epoch | loss0.8099899888038635, sample_count1 |
| Validation state_dict | Hash trước/sau khớp |
| Runtime script | 9.43327110001701s |

Environment: Windows11, CPython3.13.12, PyTorch2.13.0+cpu,2 threads. Không tạo checkpoint chính thức.

## Hồi quy

123 tests PASS, failures0/errors0/skipped0, exit0. Unittest34.671s; toàn tiến trình45.78218549999292s. Có các tests gốc dùng fake fixtures để kiểm tra riêng engine; smoke tích hợp ở trên dùng module thật, không fake.

Giữ lượt đầu123 tests với failures3/errors6: workspace git archive thiếu .git nên các tests mapping/checkout không clone/đọc lịch sử được. Chỉ sửa đóng gói metadata Git ở workspace tạm, không sửa source/tests hoặc giảm assertion; chạy lại toàn bộ thành công.

## Công bố an toàn

Chỉ file evidence trong docs/evidence/p03/b3/. Không có source/model/data/checkpoint/ZIP/workspace. Đường dẫn máy/Drive riêng được thay bằng placeholder ở bản sao; giữ nguyên mọi số liệu/hashes/kết quả. Các báo cáo gốc/addendum là tài liệu lịch sử; README và báo cáo này là kết luận cập nhật. Không dùng comment draft cũ còn PENDING làm báo cáo cuối.

## Kết luận

B3.1 và B3.2 PASS theo evidence đã cung cấp; hồi quy123/123 PASS. Evidence sẵn sàng để reviewer đọc online và đánh giá lại. Chưa có reviewer approval, chưa nghiệm thu P03, chưa training/accuracy, chưa GPU/mixed precision toàn model. Giữ PR31 Open/Draft và Issue18 Open.

Ghi chú định dạng publish: dùng xuống dòng LF và bỏ khoảng trắng cuối ba dòng log lỗi đầu; không thay đổi số liệu hoặc evidence nguồn.
