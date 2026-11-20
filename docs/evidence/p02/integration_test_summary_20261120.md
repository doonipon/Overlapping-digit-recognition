# P02 — Kết quả kiểm thử tích hợp (2026-11-20)

## 1. Unit tests — 67/67 PASS

- Kết quả đã được báo cáo trước đó: **67 tests, PASS**.
- Commit được ghi nhận đã kiểm thử: `cb74f2679b76e021f2dba06bf7877252a8b1e35`.
- Runner: `scripts/run_p02_tests.ps1`.
- Các đường dẫn log/summary từng được ghi nhận:
  - `output/test-results/unittest_20261120_131112.log`
  - `output/test-results/unittest_20261120_131112.json`

**Giới hạn evidence:** `output/test-results/` nằm trong vùng output local/ignored. Raw log và JSON summary chưa được xác minh có trong repository, vì vậy mục này là kết quả đã báo cáo, không phải raw log đính kèm.

## 2. Split integration — 60 mẫu

Kết quả integration run đã được ghi nhận trong notebook/session:
- Train: **20 samples**
- Validation: **20 samples**
- Test: **20 samples**
- Tổng: **60 samples**
- Manifest validation: PASS
- Source membership validation: PASS
- Reconstruction: **60/60 SHA-256 match**
- Dataset audit: PASS
- Source leakage: **0**

**Giới hạn evidence:** raw `split_integration_evidence.jsonl` và `split_integration_report.json` chưa được xác minh có trong repository. Đây là summary của kết quả đã báo cáo, không thay thế file evidence raw.

## 3. Registry configuration (đã có evidence trong repository)

- MNIST train/validation split: 54,000 / 6,000 nguồn
- MNIST test: 10,000 nguồn
- Seed: **42 (đã được trưởng nhóm chốt chính thức)**
- Source intersections: train-val 0, train-test 0, val-test 0
- Registry fingerprint SHA-256: `4531e70f9f72b26a3414070ae8160f2304d54d7ea83e1186ba22066041e0f709`

Các số liệu Registry được ghi trong `split_report.json` và `leakage_report.json`.

## 4. Pilot 130 ảnh

- Giữ 130 ảnh pilot trong GitHub theo quyết định trưởng nhóm.
- Pilot tạo từ Train sources.
- Existing evidence gồm Manifest, reconstruction evidence, deterministic replay evidence và reports; không tạo lại hoặc xóa ảnh trong cập nhật này.

## Ghi chú cho review

Báo cáo này tổng hợp các kết quả đã được báo cáo và các evidence file đang có. Raw logs cho 67 tests và raw integration artifacts 60 mẫu cần được đính kèm riêng nếu reviewer yêu cầu kiểm chứng trực tiếp.
