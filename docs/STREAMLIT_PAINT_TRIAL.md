# Nhận diện chữ số — Streamlit Tải ảnh và Vẽ trực tiếp

Branch `experiment/streamlit-paint-cpu`, worktree riêng
`Overlap_Digits_streamlit_paint_worktree`. Kế thừa snapshot 9 file Streamlit đã
review; các file nền này hiện đã được commit/push trên nhánh nguồn.

Trạng thái đối chiếu GitHub ngày 02/12/2026:

- HEAD `experiment/streamlit-cpu-hosting` trên GitHub:
  `48f448712c8979cb7dd4c5e1bb4117f19c092b32` (đã fetch và xác minh bằng API).
- HEAD/baseline Git local của `experiment/streamlit-paint-cpu` đã đồng bộ thành
  `48f448712c8979cb7dd4c5e1bb4117f19c092b32`, bằng HEAD nguồn đã kiểm tra.
  Baseline trước đồng bộ là `ba168c082bb90dcc250e6fb1c8da9368c0961ed3`.
- Nội dung bổ sung Paint so với HEAD Streamlit trên gồm đúng 6 file: entrypoint
  `streamlit_app.py`; `src/overlap_digits/streamlit_paint.py` và
  `src/overlap_digits/streamlit_paint.js`; `tests/test_streamlit_paint.py` và
  `tests/browser_streamlit_paint.py`; tài liệu này. Tám file nền còn lại khớp
  nội dung nhánh nguồn (bỏ khác biệt CRLF/LF khi so văn bản).
- Git index hiện đã ở baseline nguồn: `streamlit_app.py` là file modified,
  năm file Paint còn lại là untracked. Kết hợp diff tracked và untracked có đúng
  6 file; `git diff` riêng lẻ không hiển thị nội dung năm file mới. Không còn
  snapshot nền thừa trong danh sách thay đổi; chưa stage/commit/push/merge.

Không thay Web Demo Gradio/Paint chính thức, không sửa main/E1-A hoặc model.

## Chọn giải pháp canvas

Dùng HTML5 Canvas + **Components v2 chính thức của Streamlit 1.67.0**. Không dùng
`streamlit-drawable-canvas` cũ, không thêm React, Node build, CDN hoặc dependency
runtime mới. API đã đối chiếu [component](https://docs.streamlit.io/develop/api-reference/custom-components/st.components.v2.component)
và [frontend state](https://docs.streamlit.io/develop/api-reference/custom-components/component-v2-lib-frontendrendererargs).
JS/HTML là mã tĩnh được repository kiểm soát; không nội suy upload, token hoặc
metadata vào HTML. Component v2 có quyền DOM của trang, không phải sandbox bảo mật.

## Chạy local

Giữ Python 3.12 và dependencies trong `requirements.txt` đã khóa cho Linux CPU.
Hướng dẫn artifact, SHA-256, Secrets và Cloud entrypoint vẫn ở
[STREAMLIT_CPU_TRIAL.md](STREAMLIT_CPU_TRIAL.md).

```powershell
Set-Location 'C:\Users\mp\Documents\ChatGPT\Overlap_Digits_streamlit_paint_worktree'
& '..\Overlap_Digits_streamlit_worktree\.venv\Scripts\python.exe' -m streamlit run streamlit_app.py --server.address=127.0.0.1 --server.port=8501
```

Secrets riêng của worktree mới được ignore và không tracked. Dùng cùng repo
Private `donipon/overlap-digits-e0-private`, revision
`3db08a7d4f57baaf88262e50e9539ec19f759f72`, token Fine-grained read-only.
Không copy Secrets vào Git hoặc bundle public.
Mở `http://127.0.0.1:8501`. Khi đổi source, dừng server cũ rồi khởi động lại để
không tiếp tục dùng component JS/module cache cũ. Không tắt CORS/XSRF để chạy.

## Hành vi

- Tiêu đề trang/tab: **Nhận diện chữ số**. Giới thiệu AI nhận diện một hoặc hai
  chữ số viết tay; lưu ý nhỏ: “Kết quả nhận diện do AI tạo ra và có thể chưa chính xác.”
  Không hiển thị nhãn E0/REAL CPU, cảnh báo developer/operator, confidence hoặc
  tuyên bố accuracy trên giao diện công khai. Tài liệu vẫn giữ provenance E0 và
  giới hạn kiểm thử để operator triển khai đúng artifact.
- Chế độ hiển thị **Tải ảnh** / **Vẽ trực tiếp**; controls **Hoàn tác**, **Xóa**,
  **Nhận diện**, **Kết quả nhận diện**. Internal mode IDs `Upload`/`Paint` không
  đổi để bảo toàn callback/session state. Hướng dẫn kết quả rỗng theo đúng mode;
  sau Hoàn tác/Xóa hoặc vẽ tiếp cũng không giữ kết quả trước đó.
- Layout wide; desktop có hai card input/preview và kết quả cạnh nhau. Mobile
  xếp một cột; các nút canvas cao tối thiểu 44 px, có focus outline.
- Upload: PNG/JPEG, giới hạn 10 MiB/16MP; verify/kiểm tra trống trước khi bật
  Predict. Preview RGB thumbnail tối đa 560×560 chỉ để hiển thị; inference nhận
  nguyên bytes ảnh gốc qua adapter REAL CPU hiện có, không dùng thumbnail.
- Paint: raster nền trắng 280×280, bút đen 8 px, đầu nét tròn, Undo/Clear.
  Canvas CSS co giãn tối đa 420 px, giữ aspect ratio; tọa độ pointer được trừ
  border rồi scale về raster 280×280. PNG đầu ra giữ đúng geometry này.
- Tối đa 64 nét, 2048 điểm/nét để giới hạn bộ nhớ; chạm giới hạn nét yêu cầu Undo
  hoặc Clear, không âm thầm xóa nét cũ. Chưa có eraser hoặc chọn màu/cỡ bút.
- Canvas Chrome có thể mã hóa PNG RGBA opaque; server verify snapshot, kiểm
  geometry 280×280, ghép alpha trên trắng và xuất **PNG RGB không alpha** trước
  khi dùng `CpuResource.predict` → P06-A/B. Không crop/resize ngoài P06-A.
- Canvas trắng không Predict; Undo về trắng khóa Predict, Undo còn nét mở
  Predict. Snapshot có request ID/revision; thay nét/Clear xóa kết quả cũ.
- Undo loại bỏ nét cuối; vẽ tiếp tạo nét mới, không giữ lịch sử phục hồi nét đã
  bỏ. Clear xóa toàn bộ nét, sau đó có thể vẽ và dự đoán lại bình thường.
- Edit/Undo giữ ở client, không tạo rerun giữa một gesture vẽ mới. Predict
  gửi snapshot PNG + revision nguyên tử; server không nhận luồng pointer riêng.
  Raster dùng `willReadFrequently` vì readiness cần đọc pixel, tránh chuyển
  renderer giữa các lần đọc làm anti-alias khác nhau khi khôi phục lịch sử.
- Khi inference, canvas và Undo/Clear/Predict bị khóa tức thời phía client.
  Reply chỉ hiển thị khi ID/revision khớp; callback bỏ reply nếu mode/epoch đã đổi.
- Đổi Upload/Paint reset ảnh và kết quả để không mang dữ liệu từ mode cũ sang.
  Mỗi session có component state riêng; cache chỉ dùng chung model + lock.
- Backend vẫn là REAL E0, có domain shift; không confidence và không MOCK.
  UI chỉ hiển thị lỗi đầu vào phù hợp hoặc thông báo thử lại, không lộ lỗi
  hợp đồng/checkpoint/Secrets; thay đổi câu chữ không thay validation nền.

## Lỗi Predict không có kết quả — đã tái hiện và kiểm chứng sửa

Trên HTTP origin không secure, Chrome không cung cấp `crypto.randomUUID`.
Bản trước gọi hàm này vô điều kiện nên ném lỗi JS trước `setTriggerValue`;
Python callback chưa nhận request và UI không có kết quả/lỗi hữu ích. Trên
`127.0.0.1` (secure context đặc biệt của Chrome), cùng source vẫn chạy được.
Reproduction dùng hostname test trỏ loopback, không monkeypatch crypto/model.
Chưa biết URL phiên lỗi ban đầu của người dùng, nên không suy mọi lỗi mất kết
quả đều do nguyên nhân này.

Bản mới dùng randomUUID nếu có, fallback timestamp + counter + revision trong
session nếu thiếu; ID chỉ đối chiếu reply, không phải credential. Gửi trigger
thất bại sẽ mở khóa controls và báo lỗi an toàn. Lỗi khởi tạo resource trong
callback cũng có reply lỗi thay vì nuốt/để màn hình chờ. Reply chỉ được render
ở card kết quả khi request ID/revision/mode còn khớp, qua `textContent`.

CSS Components v2 dùng nội dung đa dòng: selector `[]` trong chuỗi một dòng có
thể bị Streamlit phân loại nhầm thành glob/path. Unit mới gọi API đăng ký
component thật để bắt lỗi này; không thêm asset manifest hoặc dependency.

## Kiểm thử

```powershell
$env:PYTHONPATH = "$PWD\src"
..\Overlap_Digits_streamlit_worktree\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_streamlit_paint.py -v
..\Overlap_Digits_streamlit_worktree\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
..\Overlap_Digits_streamlit_worktree\.venv\Scripts\python.exe -m pip check
git diff --check
```

`tests/browser_streamlit_paint.py` là Chrome Playwright opt-in, không phải unittest.
Playwright chỉ là dependency QA, không đưa vào requirements hosting. Runner tạo
server local của riêng nó, dùng Secrets cho server; reference CPU dùng checkpoint/
config đúng hash ngoài Git. Tham số: `--python`, `--qa-image`, `--checkpoint`,
`--config`, `--evidence` (thư mục mới). Không truyền token trong command line.

Unit dùng doubles cho lỗi/state/labels; browser dùng REAL E0 cho Upload và Paint,
đối chiếu Paint với P06-B gốc. Nét vẽ tự động là fixture chức năng, không phải
dataset đánh giá accuracy. Không sử dụng real-test hoặc synthetic test.

## Giới hạn bàn giao

Kết quả local 02/12/2026: 16 tests Paint/UI PASS, 12 tests Streamlit PASS;
full suite 326 PASS, 1 SKIP (327 discover), không FAIL/ERROR. `pip check` PASS. REAL integration gốc PASS,
khớp 65 scores với P06-B, weights không đổi qua requests đồng thời. Chrome REAL
PASS: first draw, Undo theo pixel, Clear, ba vòng thao tác nhanh, khóa khi
Predict, đổi mode nhanh, hai context độc lập, Upload lỗi/trắng, Paint RGB so với
reference P06-B; HTTP không secure nhận reply REAL; Upload PNG/JPEG có preview
trước Predict. Viewport 1366 desktop/1920 HTTP desktop, 390×844 và 360×800 đã
kiểm tra. CDP touch mô phỏng vẽ không cuộn trang, Predict REAL/Clear và layout
mobile một cột không tràn ngang. Đây không phải test điện thoại thật.
Các lệnh đều exit 0. Không đo lại peak RSS cho phiên bản preview này; không dùng
số đo bản UI cũ để khẳng định RAM hiện tại.

Browser còn kiểm tra title tab/trang, nhãn tiếng Việt, lưu ý AI, không có banner
kỹ thuật và hướng dẫn mode-specific trước khi chạy cùng toàn bộ smoke REAL.
Unit AppTest kiểm tra branding/empty state và lỗi public không chứa chi tiết
model/private. Tests dùng doubles không được coi là bằng chứng accuracy.

Trong phát triển đã lưu các lượt browser FAIL: giả định sai PNG canvas phải là
RGB; khác pixel sau redraw/readback với context mặc định; và gesture mới bị ngắt
bởi rerun edit. Bản cuối normalize PNG tại server, dùng raster đọc pixel thường
xuyên để ổn định raster và không phát rerun cho edit. Chưa đo nội bộ GPU/CPU của
Chrome để kết luận chính xác backend renderer. Browser cuối chạy lại toàn bộ các ca trên,
không chỉ chạy unit tests để kết luận lỗi đã hết.

Chưa deploy Cloud; chưa có build Linux, đo RAM Linux, URL HTTPS, cold start,
sleep/wake hoặc cloud load test. Chưa có human QA/screen reader/touch-device QA
cho component mới. Chrome headless local không thay thế các kiểm tra này.
Không suy kết quả accuracy từ smoke hoặc ba kiểu nhãn trong unit tests.
