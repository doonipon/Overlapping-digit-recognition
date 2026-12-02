# P06-C REAL CPU — kiểm chứng local 02/12/2026

Source chưa commit: PR #38 base `44225014c09b40d594d2cc797d38de3a59c6ca02`,
merge main `74b8c224cbfb15197ee2cd04374e31bd4368a51a` bằng `--no-commit`, rồi thêm
adapter/UI/tests. Không gọi đây là kết quả của một HEAD đã publish.

## Artifact và ranh giới

- Checkpoint E0 epoch 5: `71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553`.
- Config global gốc: `08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430`.
- Manifest real-dev: `b6f01f7bcdfcfd13f174a80953791c52b2deb3434a014a6e8fa821c4ad36c977`.
- Hash 100 ảnh QA/PH khớp SHA256SUMS của artifact. Không đọc ảnh real-test TH.
- UI dùng P06-B và preprocessing P06-A native từ main; không đổi model,
  mapping, checkpoint/config, loader hoặc inference. Các hằng JS P2/P3 và
  MockAdapter khớp AST bản đã QA. Chế độ MOCK mặc định không nạp E0.

## Kết quả thực thi

Windows AMD64, Python 3.12.14, PyTorch 2.15.0+cpu, Gradio 6.32.0;
Chrome local 158.0.8127.37 qua Playwright headless. CPU, OMP/MKL 2 threads.

| Phép kiểm | Kết quả |
|---|---|
| `unittest discover -s tests -p "test_web_demo*.py" -v` | 21/21 PASS, exit 0 |
| Full unittest với checkpoint thật cho test tùy chọn | 299/299 PASS, exit 0, không SKIP |
| Controller REAL và API trực tiếp | 100/100 QA/PH thành công, labels khớp |
| Replay controller REAL | 100/100 labels khớp; hash ảnh/checkpoint/config giữ nguyên |
| Chrome REAL, ba nhóm | PASS đường chạy, prediction đúng với API tham chiếu |
| Chrome blank/corrupt input, clear | PASS: lỗi không giữ prediction cũ |
| Chrome keyboard/P2 lock MOCK delay 3 giây | 4 chu kỳ/2 context PASS, exit 0 |
| Startup checkpoint thiếu/sai hash, config thiếu | exit 2, không mở server/fallback |

Full suite đầu tiên exit 1 với 3 errors thuộc mapping-checkout tests: biến
GIT_CONFIG_* kế thừa gây `missing config value GIT_CONFIG_VALUE_0` khi mock
môi trường. Lượt đạt 299/299 loại các biến này riêng ở child process test;
không sửa Git config toàn cục hoặc thay code mapping tests.

Syntax, pip check và diff check phần UI mới PASS. Cached diff của merge mặc
định exit 2 do CRLF ở 13 file evidence P04; các blob này khớp nguyên byte main.
Kiểm lại với `git -c core.whitespace=trailing-space,space-before-tab,cr-at-eol
diff --cached --check` exit 0. Không sửa evidence P04 hoặc config Git toàn cục.

## Ba mẫu browser real-dev

| Nhóm | Sample | Nhãn thật | Prediction |
|---|---|---|---|
| Single | ph_01 | [0] | [0] |
| Double khác | ph_18 | [2,7] | [7] |
| Double lặp | ph_34 | [0,0] | [0,9] |

Inference thành công không đồng nghĩa nhãn đúng. Trên 100 real-dev, all-label
40/100 và digit-count 71/100 chỉ là mô tả. Không chọn lại checkpoint/config
hoặc dùng TH để tối ưu. Khả năng giữ cặp lặp được kiểm thêm bằng fixture có
đầu ra kiểm soát; không giả mạo prediction đúng trên ảnh đôi lặp thật.

## Evidence ngoài Git và giới hạn

Gói local có `real-smoke.json`, `browser-real-results.json`, `real-browser.log`,
`real-browser-trace.zip`, ba screenshot nhóm và screenshot lỗi;
`keyboard-browser.log`, `keyboard-trace.json`, hai trace keyboard;
`ui-tests.log`, `full-tests.log`, `full-tests-clean-env.log`, `startup-errors.json`.
Không đưa binary checkpoint, config gốc, ảnh, logs hoặc traces vào Git.

## Human QA theo xác nhận ngày 02/12/2026

Nguồn: người dùng xác nhận trực tiếp trong hội thoại ngày **02/12/2026**.
Đây là biên bản xác nhận Human QA, không phải log tự động, screenshot/video mới
hoặc GitHub approval. Không gán các screenshot/trace tự động bên trên thành
bằng chứng người dùng thực hiện thao tác.

| Ca Human QA | Kết quả theo xác nhận người dùng |
|---|---|
| Upload, preview và chạy REAL trên CPU | PASS |
| Clear | PASS |
| Đổi ảnh | PASS |
| Ảnh hỏng | PASS |
| Thao tác bàn phím | PASS |
| Windows Narrator | PASS |

Không có screenshot/log/video riêng của các thao tác Human QA được bổ sung
trong lần cập nhật này. Hội thoại chưa cung cấp case ID, phiên bản Narrator,
thời điểm từng thao tác hoặc liên kết artifact thủ công. Xác nhận này không
thay thế kết quả chạy tự động **21/21 UI**, **299/299 regression**, không tạo
một lần chạy test mới và không xác nhận accuracy của mô hình.

Các ca **chưa được xác nhận riêng bằng Human QA/evidence chi tiết**: từng nhóm
ảnh đơn/đôi khác/đôi lặp với sample ID cụ thể; lỗi checkpoint/config; giới hạn
upload 10 MiB/16 megapixel; hai phiên trình duyệt thủ công độc lập. Các phép
kiểm tự động tương ứng đã có ở trên không được đổi nhãn thành Human QA.
GPU và GitHub CI cho source local này chưa được kiểm chứng; ứng dụng nhắm CPU.
Browser dùng fixture delay để kiểm cơ chế khóa P2; không khẳng định nhánh B
được nhận khi A còn chạy vì upload bị khóa. Chưa nghiệm thu chất lượng ảnh
tùy ý ngoài bộ real-dev này hoặc đóng Issue #32.
