# Khảo sát hướng giải cho Issue #4

**Phụ trách:** `doonipon`  
**Trạng thái:** Khảo sát ban đầu; các đề xuất và mốc 6 tuần dưới đây không phải kế hoạch hiện hành. Xem [PLAN.md](../PLAN.md).

Tài liệu này so sánh các cách xử lý ảnh có hai chữ số chồng chéo. Phần phân tích dùng các điều kiện nhóm đã cung cấp: đầu ra là **hai nhãn**, cho phép **hai chữ số giống nhau**, **không xét thứ tự**, có ảnh ghép từ chữ số viết tay và ảnh chồng chéo ngoài thực tế, thời gian khoảng **6 tuần**. Đây là kết quả khảo sát phương pháp cho Issue #4; các quyết định chung của nhóm sẽ được cập nhật riêng.

## 1. Điều cần phân biệt khi chọn phương pháp

**Nhận dạng hai chữ số** nghĩa là trả về hai nhãn, ví dụ `(3,8)`. **Phân tách ảnh** nghĩa là trả về hai ảnh hoặc hai mặt nạ riêng. Với đầu ra nhóm đang cần, tiêu chí hoàn thành là nhận dạng đúng hai nhãn; không dùng điểm phân đoạn ảnh để đánh giá nếu mô hình không tạo ảnh tách riêng.

Một hạn chế quan trọng: đầu ra đa nhãn gồm 10 giá trị “có/không có chữ số 0–9” không thể phân biệt một số `3` với hai số `3`. MultiMNIST trong bài CapsNet gốc chỉ ghép hai chữ số **khác lớp**; do đó không thể dùng nguyên xi cách lấy hai lớp mạnh nhất cho cặp `(3,3)`. [Sabour và cộng sự, 2017](https://papers.nips.cc/paper/6975-dynamic-routing-between-capsules.pdf).

## 2. So sánh các hướng giải

| Hướng | Các bước chính | Dữ liệu/nhãn cần có | Ưu điểm | Khó khăn trong bài toán này |
| --- | --- | --- | --- | --- |
| **A. Tách trước, nhận dạng sau** | Nhị phân hóa ảnh; tìm hai vùng chữ số bằng thành phần liên thông, distance transform/watershed hoặc phương pháp tương tự; nhận dạng từng vùng. | Ảnh chồng chéo và hai nhãn; ảnh/mặt nạ riêng nếu muốn kiểm tra bước tách. | Từng bước dễ quan sát, có thể biết lỗi do tách hay do nhận dạng. | Hai chữ số đè nét có thể nhập thành một vùng. Phần nét chung không dễ gán cho cả hai số; bước tách sai sẽ kéo theo nhận dạng sai. |
| **B. Nhận dạng trực tiếp bằng CNN** | Đưa toàn bộ ảnh vào CNN; dự đoán một cặp chữ số. | Mỗi ảnh và cặp nhãn đúng, gồm cả cặp lặp như `(3,3)`. | Phù hợp đầu ra chỉ cần nhãn; kiến trúc tương đối đơn giản để làm mốc so sánh. | Cần dữ liệu đủ đa dạng cho các cặp và mức chồng chéo; ảnh ngoài thực tế có thể khác ảnh ghép để huấn luyện. |
| **C. Mô hình biểu diễn từng đối tượng** | Học hai biểu diễn/đầu ra cho hai chữ số, rồi dự đoán nhãn của từng đối tượng; có thể nghiên cứu mạng hai đầu ra hoặc biến thể CapsNet. | Ảnh và hai nhãn; cần mục tiêu huấn luyện bổ sung nếu dùng bộ giải mã tái tạo. | Gần với cách mô hình hóa từng đối tượng trong ảnh chồng. | Phức tạp hơn hướng B. CapsNet MultiMNIST gốc không xử lý hai đối tượng cùng lớp trong thiết lập đã công bố, nên phải thay đổi đầu ra hoặc cách huấn luyện. |

OpenCV có hướng dẫn dùng distance transform và watershed để tách vật thể chạm nhau; đây là cơ sở để thử hướng A trên tập nhỏ, **chưa bảo đảm** tách được nét chữ số đè mạnh. [Tài liệu OpenCV](https://docs.opencv.org/4.10.0/d2/dbd/tutorial_distance_transform.html).

Bài [Dynamic Routing Between Capsules](https://papers.nips.cc/paper/6975-dynamic-routing-between-capsules.pdf) thử nhận dạng và tái tạo hai chữ số MultiMNIST, đồng thời dùng CNN làm đối chứng. Kết quả của bài đó không chứng minh CapsNet luôn tốt hơn CNN trên dữ liệu khác. [Gu và cộng sự, 2021](https://arxiv.org/abs/2103.15459) phân tích thêm các thành phần của CapsNet và cho thấy kết quả phụ thuộc vào cách xây dựng đối chứng.

## 3. Mốc so sánh đề xuất

**CNN phân loại 55 cặp không xét thứ tự** là mốc thử đầu tiên. Với 10 chữ số và cho phép lặp, có `10 × 11 / 2 = 55` cặp từ `(0,0)` đến `(9,9)`. Chẳng hạn `(3,8)` và `(8,3)` cùng một lớp, còn `(3,3)` là một lớp riêng. Đây là **thiết kế đề xuất cho nhóm**, không phải mô hình 55 lớp từ bài CapsNet gốc.

Nếu mốc này đã chạy ổn, có thể thử **mạng hai đầu ra 10 lớp**. Khi đó phải xử lý việc hai đầu ra có thể đổi chỗ: một dự đoán `(3,8)` vẫn đúng với nhãn `(8,3)`. Hướng hai đầu ra linh hoạt hơn cho từng đối tượng nhưng có thêm việc thiết kế hàm mất mát và kiểm tra hai đầu ra; vì vậy nên làm sau mốc 55 cặp.

Hướng A nên được thử như một **đối chứng xử lý ảnh** trên vài trường hợp chạm nét và đè nét. Nếu nó chỉ hiệu quả khi hai chữ số gần như tách rời, ghi rõ giới hạn đó. Việc tái tạo hai ảnh chữ số riêng không cần thiết cho tiêu chí hai nhãn hiện tại, nên không đề xuất làm trước các mốc trên.

## 4. Cách đánh giá

1. **Độ chính xác cả cặp (chỉ số chính):** chỉ tính đúng khi đủ hai nhãn đúng, không xét thứ tự. Ví dụ `(8,3)` đúng với `(3,8)`, nhưng `(3,8)` sai với `(3,3)`. Có thể tính bằng cách sắp xếp hai nhãn rồi so sánh hai cặp. Không chuyển cặp lặp thành tập `{3}`, vì như vậy sẽ mất thông tin số lần xuất hiện. Tài liệu scikit-learn mô tả *subset accuracy* là yêu cầu toàn bộ nhãn khớp; ở đây nhóm cần áp dụng thêm quy ước cặp có lặp. [Tài liệu scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html).
2. **Theo nguồn ảnh:** báo cáo riêng ảnh ghép từ chữ số viết tay và ảnh chồng chéo ngoài thực tế. Nếu chỉ huấn luyện trên ảnh ghép, kết quả ảnh thật cần được trình bày như phép thử khả năng chuyển sang dữ liệu ngoài thực tế.
3. **Theo kiểu cặp:** báo cáo riêng cặp giống nhau và cặp khác nhau; nếu có đủ ảnh, xem thêm những cặp thường bị nhầm.
4. **Theo mức chồng chéo:** dùng một quy tắc cố định để chia ảnh ít/vừa/nhiều chồng chéo, rồi so sánh tỷ lệ đúng và lưu vài ảnh thất bại điển hình.
5. **Tránh rò rỉ dữ liệu:** chia ảnh chữ số gốc thành tập huấn luyện và kiểm tra **trước khi ghép cặp**. Với ảnh ngoài thực tế, không để cùng ảnh hoặc bản cắt gần như giống hệt xuất hiện ở cả hai tập. Đây là đề xuất thiết kế thí nghiệm của nhóm.

Không dùng IoU hoặc SSIM làm chỉ số chính nếu mô hình chỉ trả về nhãn. Hai chỉ số đó phù hợp khi nhóm thực sự tạo mặt nạ hoặc ảnh chữ số riêng.

## 5. Tính khả thi trong khoảng 6 tuần

| Giai đoạn | Việc nên làm | Kết quả cần có |
| --- | --- | --- |
| Tuần 1–2 | Chuẩn bị và kiểm tra nhãn; tạo cặp từ ảnh chữ số viết tay; thu thập, gắn nhãn ảnh ngoài thực tế. | Tập huấn luyện/kiểm tra tách biệt, có cả cặp giống nhau. |
| Tuần 3 | Huấn luyện CNN 55 cặp và đánh giá theo các nhóm dữ liệu. | Mốc kết quả đầu tiên và ví dụ sai. |
| Tuần 4 | Thử tiền xử lý hoặc phương pháp tách trước trên một tập nhỏ; so sánh với mốc. | Biết hướng A có giúp trên ảnh chồng thật không. |
| Tuần 5 | Cải thiện mốc hoặc thử mạng hai đầu ra/biến thể CapsNet nếu dữ liệu và thời gian cho phép. | Một phương án bổ sung được đánh giá trên cùng tập kiểm tra. |
| Tuần 6 | Phân tích lỗi, tổng hợp bảng kết quả và hoàn thiện báo cáo/demo. | Kết luận có bằng chứng và giới hạn rõ ràng. |

Đây là kế hoạch kỹ thuật **đề xuất**, không phải lịch chung đã chốt. Khâu khó dự đoán nhất là thu thập đủ ảnh ngoài thực tế có hai nhãn đáng tin cậy.

## 6. Kết luận và đề xuất cho Issue #4

- Bắt đầu bằng **CNN 55 cặp** vì đáp ứng trực tiếp yêu cầu hai nhãn, cặp lặp và không xét thứ tự.
- Thử phương pháp tách trước trên tập nhỏ để có đối chứng và hiểu giới hạn khi nét chồng mạnh.
- Chỉ thêm mô hình hai đầu ra hoặc CapsNet sau khi có mốc CNN và bộ đánh giá ổn định; khi dùng CapsNet phải xử lý rõ trường hợp hai chữ số cùng lớp.
- Đánh giá riêng ảnh ghép và ảnh ngoài thực tế, cặp lặp và cặp khác nhau; dùng độ chính xác cả cặp làm chỉ số chính.
