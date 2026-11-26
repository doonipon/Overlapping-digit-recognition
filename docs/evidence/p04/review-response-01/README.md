# Giải trình REQUEST CHANGES · PR #27

Đối chiếu [review của Phương](https://github.com/doonipon/Overlapping-digit-recognition/pull/27#pullrequestreview-6061284583) và [Issue #19](https://github.com/doonipon/Overlapping-digit-recognition/issues/19) tại HEAD `ce4078d13110e1ed34d40d82b027477c702f7da0`. So với source pilot `832bdb0c6e29f13576785b2aececb5a56be081de`, HEAD chỉ bổ sung evidence P04. Source, tests, notebook và cấu hình của lần chạy pilot giống HEAD.

## 1. Phạm vi resume ở ranh giới epoch

Notebook tạo train DataLoader với `shuffle=True` và `torch.Generator().manual_seed(seed)`. Checkpoint lưu seed và metadata nhưng chưa lưu hoặc khôi phục trạng thái RNG hay DataLoader generator. Generator của phiên huấn luyện liên tục đã tiến trạng thái sau epoch 1. Cùng seed trong runtime mới chỉ khởi tạo lại trạng thái ban đầu, nên thứ tự shuffle có thể khác. Resume không bảo đảm tái lập chính xác thứ tự dữ liệu hoặc tương đương từng bit với train liên tục.

Runner đối chiếu config và metadata của run, nạp model weights và trạng thái Adam từ `last.pt`, nối history đã lưu và chạy từ epoch kế tiếp. Evidence Colab ghi nhận model weights, Adam, epoch và metadata được khôi phục ở ranh giới epoch 1, bắt đầu lại ở epoch 2, nối history đến epoch 5 và tiếp tục cập nhật weights. Xem [restore preflight](../pilot/resume-epoch-2-5/restore_preflight.json), [resume verification](../pilot/resume-epoch-2-5/resume_verification.json) và [audit pilot](../P04_PILOT_AUDIT.md).

Issue #19 yêu cầu bảo toàn optimizer, epoch và config khi tiếp tục train. Phạm vi trên đang chờ Phương xác nhận.

## 2. Evidence tích hợp tại HEAD

Workflow P04 chạy `test_training_*.py`. Lần chạy local trên checkout sạch sử dụng CapsNet và Margin Loss chính thức từ `src`, chạy trực tiếp `test_p04_integration.py` trên Windows CPU. Cả smoke/resume CapsNet, manifest P02 tới batch và biên dịch cell notebook đều PASS. Kết quả 3/3, 0 fail/error/skip, exit code 0. Đây là kiểm thử tích hợp local trên fixture. Lần train/resume độc lập trên Colab do Thảo phụ trách vẫn đang chờ. [Log gốc](integration.log) · [Metadata](integration.json)

## 3. Kiểm tra bundle khóa

Đã tính lại SHA-256 ZIP, kiểm CRC, giải nén ngoài repo và tính SHA-256 từng tệp từ `integrity/SHA256SUMS`. Cả 1.638 tệp khớp, gồm 1.625 PNG. Không có tệp thiếu, PNG ngoài danh sách, hay hash sai. Manifest train có 1.300 mẫu, val có 325, mỗi split phủ 65 lớp. Manifest chung khớp tập hợp hai split và tham chiếu đúng toàn bộ PNG. Metadata khóa trong ZIP trùng byte với bản công bố. Hash manifest chung, train, val, registry, generator config và pilot config đều khớp. [Log từng tệp](dataset-integrity.log) · [Metadata](dataset-integrity.json)

## Hướng dẫn Thảo chạy độc lập

1. Checkout sạch source pilot `832bdb0c6e29f13576785b2aececb5a56be081de`, nhận `P04-pilot-bundle-v1.zip` qua kênh bàn giao và dùng notebook gốc theo [hướng dẫn pilot](../README.md). Trước train lần đầu và trước mỗi lần resume trên runtime mới, kiểm tra lại ZIP và toàn bộ tệp, kể cả PNG. Chạy các lệnh sau trong shell Linux/Colab, từ nơi chứa ZIP. Dùng thư mục tạm mới mỗi lần.

   ```bash
   set -eu
   zip="$(realpath P04-pilot-bundle-v1.zip)"
   printf '%s  %s\n' '4bacd70975ecf84165f5f8e7450d93123e57dae2ce2968d1f4bbdf129b714928' "$zip" | sha256sum -c -
   unzip -t "$zip"
   check_dir="$(mktemp -d)"
   unzip -q "$zip" -d "$check_dir"
   cd "$check_dir/bundle-v1-locked"
   sha256sum -c integrity/SHA256SUMS
   sha256sum manifest.jsonl train.jsonl val.jsonl source_split_registry.json configs/mnist_generator_v1.json configs/p04_pilot_v1.json
   ```

   Đối chiếu sáu hash cuối với [lock-metadata đã công bố](../pilot/data-lock/lock-metadata.json). Dùng đúng các manifest, registry, config và PNG đã kiểm tra trong lần chạy. Dừng nếu có lỗi kiểm tra. Lưu log kiểm tra ở cả hai runtime.

2. Chọn Colab CPU, đặt `EXPECTED_HEAD` bằng SHA source pilot, `USE_TEMPORARY_DEPENDENCIES=False` và `RUN_ID` riêng. Dùng thông số overfit và cấu hình theo hướng dẫn pilot. Đặt `CONFIRMED_PILOT=True`, `RESUME=False`, `STAGE_END_EPOCH=1`. Lưu evidence epoch 1, gồm history, checkpoint metadata, learning curves và SHA-256 của best/last.
3. Mở runtime mới và kiểm tra bundle lại theo bước 1. Giữ nguyên source, config, bundle, `OUTPUT_ROOT` và `RUN_ID` của chính lần chạy này. Đặt `RESUME=True`, `STAGE_END_EPOCH=None` để chạy epoch 2–5 từ `last.pt`. Đối chiếu `restore_preflight.json` và `resume_verification.json` về weights, Adam, epoch, config, metadata, history, weights tiếp tục cập nhật và best checkpoint. Kiểm tra best/last và learning curves sau resume. Ghi rõ giới hạn thứ tự shuffle ở mục 1.
4. Lưu riêng evidence của reviewer, gồm SHA source/bundle, log integrity hai runtime, môi trường, RUN_ID, history, metadata, kết quả restore, learning curves và nhận xét. Lưu checkpoint trên Drive theo hướng dẫn pilot.

**Trạng thái nghiệm thu** · `PENDING INDEPENDENT REVIEW / ACCEPTANCE`. Phương xác nhận phạm vi resume và review lại sau khi Thảo hoàn thành lần chạy độc lập.
