# Evidence đánh giá cuối

- [Cấu hình và lịch sử](training/) giữ các model E0/E1/E2. [Lịch sử đầy đủ E0 đã nghiệm thu](../p04/extended-experiment-v1/training_history.csv) có 9 epoch, checkpoint best lưu lịch sử đến epoch 5.
- [Provenance](provenance/) ghi checksum ZIP, mapping, checkpoint, config, registry và source. [Báo cáo](evaluation/REPORT.md) và [bảng metrics](evaluation/metrics.csv) chứa số đúng/sai, nhóm nhãn và overlap.
- [Prediction CSV](evaluation/predictions/) có 12 file, mỗi file một mô hình và một tập. [Manifest](evaluation/manifests/) giữ nguyên bytes của bốn tập. [Chỉ mục lỗi](evaluation/errors/) trỏ tới 80 ảnh đã lưu ở evidence riêng. Ba [hình báo cáo](report_figures/) có PDF và PNG 300 DPI. Metadata xác định sáu mẫu lỗi bằng sample ID nhỏ nhất trong từng nhóm và từng test split.

Chạy từ repository root:

```powershell
$env:PYTHONPATH = 'src;.'
python scripts/verify_final_evidence.py
```

Tái lập inference vào một thư mục mới. Các đường dẫn minh họa nằm bên ngoài Git. Thư mục evidence real-v2 phải gồm `real-v2/`, `comparison/comparison.json` và `final-report.json` gốc. Gói E1 cần receipt, history, checkpoint và các file có trong receipt. Gói E2 cần ZIP cuối và thư mục giải nén của nó. Xin đúng artifact qua owner, giữ nguyên nhãn và preprocessing đã khóa.

```powershell
python scripts/evaluate_final.py `
  --e0-zip ../private-data/dataset-39000-v1.zip `
  --mnist-raw ../private-data/MNIST/raw `
  --e0-checkpoint ../private-artifacts/e0/best.pt `
  --e1-train ../private-data/e1-completed `
  --e1-artifacts ../private-artifacts/e1 `
  --e2-artifacts ../private-artifacts/e2 `
  --e2-evidence-zip ../private-artifacts/E2-E-final-evidence.zip `
  --e2-verification docs/evidence/final/provenance/e2-artifact-verification.json `
  --real-evidence ../private-data/real-v2-review-artifacts `
  --out output/final-reevaluation
```

Đối chiếu class ID và trạng thái trên từng dòng CSV, metrics và SHA manifest. Thời gian inference có thể khác máy. Các tài liệu phát hành source giữ nguyên run ID và thuật ngữ `E2-E` trong provenance. Test đã khóa chỉ dùng để báo cáo, không chọn checkpoint hoặc chỉnh tham số.
