# Streamlit REAL CPU E0 — thử nghiệm hosting độc lập

Không thay thế Web Demo Gradio/Paint, không dùng MOCK, không training. Baseline
P06-C: `ba168c082bb90dcc250e6fb1c8da9368c0961ed3`. Chưa publish Community Cloud.

## Chạy local

Python 3.12, môi trường riêng; từ repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:E0_CHECKPOINT_PATH = 'D:\private\best.pt'
$env:E0_CONFIG_PATH = 'D:\private\locked-preprocessing-real-v2.json'
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address=127.0.0.1
```

Đường dẫn ví dụ; operator phải dùng artifact hợp lệ, không tải bản khác thay thế.
Requirements chỉ gồm Streamlit, CPU PyTorch, NumPy, Pillow và Hugging Face Hub;
không cần Gradio/torchvision cho ứng dụng này. Bộ full regression cũ vẫn cần các
dependency của repository (gồm Gradio). Không ghi artifact vào thư mục public.

Ứng dụng chỉ nhận PNG/JPEG một frame, tối đa 10 MiB và 16.000.000 pixel;
xác minh nội dung thật, không tin extension. Chọn ảnh → Dự đoán; nút x của uploader
xóa ảnh/kết quả. Đổi ảnh cũng xóa kết quả cũ. E0 có domain shift: kết quả không phải
cam kết accuracy. Không có confidence giả hoặc lựa chọn MOCK.

## Artifact và cache

SHA-256 cố định:

| Artifact | SHA-256 |
|---|---|
| E0 best.pt | `71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553` |
| P06-A global JSON | `08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430` |

Factory gốc `ExperimentalE0Session.from_e0_checkpoint` tiếp tục kiểm chứng
checkpoint theo P06-B. Config được hash cả byte thực sự đưa vào JSON parser.
`predict_request(input_mode="real-image")` thực hiện preprocessing/inference gốc;
không thay model, mapping, tensor hoặc geometry.

Một `st.cache_resource` process-global giữ model + lock; lock bao cả decode và
inference để hạn chế RAM khi nhiều request. Mỗi request trả dict/list mới. Upload
và prediction chỉ ở session của caller, không đưa vào cache dùng chung. Không ghi
ảnh upload xuống đĩa trong adapter; Streamlit giữ upload trong RAM. Thay secret
hoặc artifact cần operator restart/clear cache. Không bật static file serving.
Public UI chỉ hiển thị lỗi an toàn, không traceback, đường dẫn hay credential.

## Chuẩn bị Community Cloud — chưa triển khai

Chọn repository/branch đã được cho phép, entrypoint **streamlit_app.py**, Python
**3.12** trong Advanced settings. Cloud tự chạy `streamlit run streamlit_app.py`;
không dùng start command/PORT kiểu Render. Không pin host localhost trong source.
Repo GitHub private cần cấp quyền hợp lệ cho Community Cloud.

Nguồn artifact đã xác minh: Hugging Face **Private model repo**
`donipon/overlap-digits-e0-private`, revision cố định
`3db08a7d4f57baaf88262e50e9539ec19f759f72`. Hai file phải có đúng tên
`best.pt`, `locked-preprocessing-real-v2.json` và SHA-256 trong bảng phía trên.
Trong Advanced settings → Secrets của Community Cloud, nhập hai khóa sau:

```toml
E0_ARTIFACT_REPO = "donipon/overlap-digits-e0-private"
E0_ARTIFACT_REVISION = "3db08a7d4f57baaf88262e50e9539ec19f759f72"
```

Thêm `ARTIFACT_READ_TOKEN` trực tiếp trong ô Secrets riêng tư bằng token
Fine-grained được phép đọc artifact; không chép giá trị token vào tài liệu,
source, chat hoặc logs. Metadata token local đã kiểm tra có
`repo.content.read`, global permissions rỗng, không có quyền ghi; scope đọc hiện
áp dụng cho user `donipon`, rộng hơn riêng repository này. File Secrets local
được Git ignore và không tracked; không upload file này vào GitHub.

Không đặt hai biến đường dẫn local trên Cloud. Downloader chỉ gọi endpoint HF
chính thức với token explicit, xác minh SHA trước load và xóa cache download tạm
ngay sau load, kể cả lỗi. Không có endpoint tải checkpoint trong ứng dụng.
Đây là bảo vệ tại lớp ứng dụng, không thay thế trust/security của nhà cung cấp;
owner phải cho phép nhà cung cấp xử lý model private. Quyền đọc Private tại đúng
revision và checksum cả hai artifact đã được kiểm chứng từ Windows bằng token
trong Secrets; không dùng OAuth fallback. Không thử ghi hoặc xóa artifact.

Sau khi bổ sung hai khóa trên vào Secrets local, đã chạy lại 12 tests Streamlit
và full suite (310 PASS, 1 SKIP), `pip check`, syntax và diff check. Kiểm thử REAL
gọi chính `get_resource()` đọc Secrets, không có environment override; observer
chỉ ghi tên/kích thước/checksum của download thật, không thay downloader/model.
Cả hai artifact khớp hash, bốn lần lấy cache cùng resource và chỉ tải hai file.
Ảnh QA PNG cùng JPEG codec fixture cho `[1,1]`, class 20; 65 scores khớp factory
P06-B gốc với sai khác tối đa 0.0. Bốn requests đồng thời không đổi weights;
thư mục download tạm được xóa sau load. Đây là smoke Windows, không phải accuracy
evaluation hoặc bằng chứng build/inference trên Community Cloud.

## Kiểm thử và giới hạn bằng chứng

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_streamlit_trial.py -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B tests/run_streamlit_trial.py --checkpoint $env:E0_CHECKPOINT_PATH --config $env:E0_CONFIG_PATH --qa-image D:\private\qa_01.png --evidence output\new-real-run
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

Evidence local nằm ở `output/streamlit-review/` (ignored): logs, REAL reference
comparison, Chrome traces/screenshots và RSS samples. Unit tests dùng doubles cho
lỗi mạng/artifact/factory, không coi chúng là inference thật. Runner REAL dùng E0
đúng hash, ảnh QA được phép và factory P06-B gốc độc lập; JPEG là fixture codec
từ ảnh QA, không phải mẫu accuracy mới. Không đọc real-test/synthetic test.

QA environment Windows/Python 3.12.16 tái sử dụng read-only site-packages PyTorch
CPU đang hoạt động của môi trường gốc qua `.pth`; Streamlit/deps được cài trong
venv mới. Không thay môi trường cũ. Vì vậy đây chưa phải clean Linux deployment.
Linux wheel resolver dry-run thành công không chứng minh DLL/runtime Linux hoặc
hosting build thành công. Peak RSS Windows không tương đương Linux cgroup/quota.

### Kết quả local ngày 02/12/2026

- Unit thử nghiệm: **12 PASS**, exit 0. Full suite: **310 PASS / 1 SKIP / 0 FAIL /
  0 ERROR** (311 được discover), exit 0. Một smoke checkpoint tùy chọn của suite
  gốc bị SKIP; runner REAL riêng đã thực thi E0 đúng hash, không dùng SKIP đó để
  suy luận inference PASS.
- REAL runner: PNG QA và JPEG codec fixture đều `[1,1]`, class 20, 65 scores
  khớp reference P06-B với sai khác tối đa 0.0. Bốn requests concurrent cho cùng
  kết quả, model state hash giữ nguyên; bốn lần lấy cache cùng một resource.
- Chrome headless: health HTTP 200, model sẵn sàng, REAL predict, native clear,
  đổi ảnh/xóa kết quả cũ, hai browser context độc lập, ảnh trắng và hỏng: PASS.
  16MP PNG là fixture kiểm tra tài nguyên, không phải ảnh đánh giá accuracy.
- Browser probe hai lượt đầu FAIL do locator nút xóa không đúng Streamlit 1.67
  (`Remove qa.png`); đã giữ log FAIL, sửa test locator theo DOM thực tế và chạy
  lại toàn bộ browser probe PASS. Không sửa app để né test.
- RAM server process tree (browser/driver không tính): startup trước model
  **61.27 MiB**, model load **340.51**, cached idle **340.01**, ordinary predict
  **355.82**, hai session **281.69**, 16MP predict **466.27** (peak lấy mẫu 20ms).
  OS peak working set **514.69 MiB**: sampled RSS có thể bỏ lỡ peak ngắn. Không
  kết luận hai session dùng ít RAM hơn một session: Windows có thể trim working set.
- `pip check`, AST syntax và `git diff --check`: PASS. Wheel resolver dry-run
  Linux x86_64/Python 3.12: PASS; **chưa chạy Linux/build Cloud**.
- Server do probe tạo được terminate sau kiểm thử; đây không phải bằng chứng
  graceful shutdown của Cloud. Adapter không ghi ảnh upload ra đĩa; cache artifact
  tạm được kiểm tra xóa sau load cả nhánh success/failure. Không bảo đảm browser/
  Streamlit giải phóng RSS ngay khi xóa widget hoặc đóng tab.

Trace/screenshot: `output/streamlit-review/browser-final/`; REAL report:
`output/streamlit-review/real-integration/integration.json`. Chỉ sử dụng một ảnh
QA được phép cho smoke; **chưa đánh giá accuracy hoặc đủ ba nhóm ảnh**. Chưa có
human QA, Cloud two-session/load test hoặc Linux memory measurement. Kiểm tra
artifact private local đã có bằng chứng riêng; không coi đó là kết quả Cloud.

Community Cloud cung cấp tài nguyên hạn chế và có thể thay đổi: tài liệu quản lý
ghi mức tham khảo lịch sử (Feb 2024), không phải cam kết quota hiện tại cho app.
Không suy luận đủ RAM từ unit tests hay hạn mức tối đa quảng bá. Cần đo lại trên
hosting thật, cold start, sleep/wake, hai session, tải lớn, quyền artifact và logs.
Chưa có hosting URL, cloud health, billing hay quyền publish được xác minh.

Tài liệu chính thức đã đối chiếu:

- [Dependencies/Linux](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Deploy/Python/Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Resource limits và sleep](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
- [Cache resource/thread safety](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource)
- [Uploader limits và kiểm tra nội dung](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
