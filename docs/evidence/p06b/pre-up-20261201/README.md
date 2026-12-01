# P06-B — evidence final pre-UP, 01/12/2026

PASS kỹ thuật trên snapshot main 41d7f22efed2e2d837be22e632d80ce160f4040d.
PR28/PR37 đã merge theo GitHub; hai merge commit là ancestor của main đã fetch.

- Regression mới trong clone cách ly:262/262 PASS,0 fail/error/skip,exit0.
  Bao gồm P06-B42 (inference17,request9,E0 adapter16), P06-A31+15,
  checkpoint P04 8 và integration P04 3. Đây là các tập con giao với full262,
  không cộng tổng thành số test độc lập.
- Smoke mới trên main dùng P06-A native:100/100 QA/PH thành công,0 lỗi,exit0,
  khoảng2.753 giây. Prediction class IDs100/100 khớp lượt smoke trước.
- All-label40/100,digit-count71/100 chỉ mô tả dev, không accuracy nghiệm thu.
-212 tests PASS và smoke3.25 giây là kết quả lịch sử, không đổi thành lượt mới.
- Không đọc ảnh TH/test manifests, không training hoặc sửa checkpoint/config.
- Loader P04 và preprocessing main giữ nguyên Git blob. Source/tests P06-B
  giữ nguyên SHA-256 so với baseline trước nhiệm vụ.
- Clone dùng chung objects ở output/pre-up-20261201-01/integrated; đủ15 file
  baseline được overlay từng byte, không có path collision với main.
- Bổ sung cuối chỉ docs/evidence; manifest overlay cuối ghi đủ17 file P06-B.

Evidence/log đầy đủ ngoài Git tại output/pre-up-20261201-01/:
baseline.json,overlay_15_files.json,integration_summary.json,main_regression.log,
main_regression_exit.txt,integrated_smoke.log,integrated_smoke_exit.txt,
integrated_smoke/{data_gate.json,predictions.csv,predictions.jsonl,smoke_result.json},
final_audit.json,final_P06B_git_v2.patch,task_only_vs_baseline_v2.diff và report A–J.
Không đưa input ZIP/sidecar,checkpoint,ảnh/log/cache vào patch code.
Không stage/commit/push/merge/tạo PR. Chờ Phương final review trước UP.
