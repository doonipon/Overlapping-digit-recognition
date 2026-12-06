# Nhận diện chữ số E2-E trên Streamlit

Bản Streamlit dùng CPU FP32, CapsNet E2-E epoch 25 và argmax trên 65 lớp. Ảnh tải lên và PNG từ canvas đều đi qua preprocessing P06-A và inference P06-B. Kết quả gồm các chữ số được dự đoán và số lượng chữ số, giữ nguyên trường hợp hai chữ số trùng nhau.

## Chạy trên máy cá nhân

Từ repository root với Python 3.12, cài bộ phụ thuộc trong môi trường Python riêng.

```powershell
python -m pip install -r deploy/streamlit-e2e/requirements.txt
$env:E2E_WEIGHTS = '../private-artifacts/e2e-inference-only.pt'
$env:E2E_PREPROCESSING = '../private-artifacts/locked-preprocessing-real-v2.json'
python -m streamlit run deploy/streamlit-e2e/app.py --global.developmentMode false --server.fileWatcherType none --server.address 127.0.0.1 --server.port 8502 --theme.base dark --client.showErrorDetails none --browser.gatherUsageStats false
```

Mở [demo local](http://127.0.0.1:8502). Dùng Ctrl+C trong terminal đã khởi động Streamlit để dừng.

## Artifact khóa

| Artifact | SHA-256 |
| --- | --- |
| `best.pt` nguồn, epoch 25, run `e2e-120k-run01` | `6f22e811455e6ff96898a66547443d50a4ff0798ed7b3b1a2a05abf91b4e3166` |
| `e2e-inference-only.pt` | `1ad0db7a7cd485e7d462483d4118c69a498916ffb1ad9ae739bb2121ed29fb3f` |
| `locked-preprocessing-real-v2.json` | `08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430` |

File inference-only có 27.975.698 byte. File chứa trọng số và metadata nhận diện checkpoint. Ứng dụng kiểm SHA-256, run ID, best epoch, mapping rồi nạp trọng số với `strict=True`. Tiến trình dùng một model cache và một khóa inference. Input và kết quả được quản lý theo session trình duyệt.

## Chuẩn bị Streamlit Community Cloud

1. Sau khi duyệt đưa code lên GitHub, chọn repository `doonipon/Overlapping-digit-recognition`, branch đề xuất `experiment/streamlit-e2e` và main file `deploy/streamlit-e2e/app.py`. Chọn Python 3.12 trong Advanced settings. Đề xuất tên miền `overlap-digits-e2e.streamlit.app`, tùy khả dụng.
2. Tải **chỉ** file inference-only và cấu hình preprocessing vào một Hugging Face Model Repository **Private** do owner quản lý. Ghi lại commit SHA đầy đủ và cấp token Fine-grained read-only giới hạn ở repository này.
3. Nhập ba trường sau vào Secrets của ứng dụng. Thay giá trị mẫu tại Cloud. Cho phép công chúng truy cập app sau khi nghiệm thu.

```toml
E2E_ARTIFACT_REPO = "owner/overlap-digits-e2e-private"
E2E_ARTIFACT_REVISION = "commit-sha-40-ky-tu"
E2E_ARTIFACT_READ_TOKEN = "nhap-token-truc-tiep-tai-streamlit"
```

Source triển khai gồm `app.py`, `runtime.py`, `paint.py`, `streamlit_paint.js`, `requirements.txt` và tài liệu này. Các module P06 có sẵn trong repository. Giữ checkpoint nguồn, optimizer state, lịch sử huấn luyện, dataset, ảnh QA, logs và Secrets ngoài Git. Artifact được tải vào thư mục tạm, nạp vào RAM và xóa bản tạm sau khi load.

Kiểm tra HTTPS, canvas cảm ứng, tải ảnh, dự đoán, RAM và khởi động lại sau khi ngủ trên bản Cloud thực. [Tài nguyên và chế độ ngủ](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) · [Dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) · [Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).
