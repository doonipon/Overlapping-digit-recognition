# P04 E0

[Đọc báo cáo E0](P04_E0_REPORT.md) và mở `notebooks/P04_extended_experiment_v1.ipynb` để tái lập validation. ZIP gốc, dataset, notebook Colab gốc và checkpoint lưu ngoài Git. `experiment_manifest.json` là manifest gói gốc; `SHA256SUMS` áp dụng cho nội dung công bố tại đây.

## Truy cập artifact gốc

Năm tệp sau được lưu ngoài Git trong thư mục artifact E0 do người phụ trách @QuynhAnh17122006 quản lý. Liên hệ người phụ trách để xin quyền đọc và nhận vị trí tải. Sau khi tải, đối chiếu SHA-256 trước khi sử dụng.

| Tệp | Vai trò | SHA-256 |
|---|---|---|
| `E0-experiment-32500-val3250-test3250-wd-es-v1-evidence.zip` | Evidence gốc dùng để đối chiếu báo cáo, metrics và provenance. | `88f7f925b4bcd18ef4f1905cc90138590cdf02212eb047c7d1abf38bd455c960` |
| `E0-experiment-32500-val3250-test3250-wd-es-v1-evidence.zip.sha256` | Sidecar dùng đối chiếu SHA-256 của ZIP evidence. | `3826492d9913483750d2f20b410c934d716a711df0b758d2f33fe3e84d9201b7` |
| `P04_E0_WeightDecay_1e_5.ipynb` | Notebook Colab thực tế dùng để huấn luyện E0. | `b4a90f1316b229f7227a22dd898c3e8434583bccee13873d76c55e482dc559bf` |
| `dataset-39000-v1.zip` | Dataset đã khóa, chứa ảnh và Manifest theo split. | `21f24d11f8603d8e15c0af4b39342e57476cc4a3d0f52cdc7633575bd4d06868` |
| `experiment-32500-val3250-test3250-wd-es-v1-20261129T145702Z-1-001.zip` | Kết quả huấn luyện gốc, chứa best.pt và last.pt. | `04445b5ec84b4c536f291972053ec1caedb5b673a4d439b7a433f256b0bfa84f` |

Notebook trong repository chỉ chạy lại validation từ dataset đã khóa và checkpoint đã tạo. Dùng notebook Colab gốc để xem quy trình huấn luyện đã chạy.
