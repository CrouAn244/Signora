# Slide, kịch bản demo và câu hỏi bảo vệ

Bản nháp 25/12/2026. Thời lượng trình bày: [CẦN ĐIỀN: hỏi giảng viên]. Dàn ý này tính cho khoảng 10–12 phút nói và 5 phút demo. Chỗ ghi `[SỐ]` chỉ điền từ `D:/signora-derived/runs/test/tables.md` hoặc tệp nguồn ghi cạnh. Chưa có số thì nói "chưa đo".

Tệp PPTX dựng từ mục 1 bằng `scripts/build_report.py`. Gạch đầu dòng lên slide, "Lời nói" vào ghi chú người nói. Dòng **Trình bày** chọn cách vẽ: `số lớn`, `hai cột`, `sơ đồ`, `ảnh <đường dẫn>`, `bảng <tên bảng trong bao-cao.md>: <cột>`. Bảng số liệu lấy thẳng từ `bao-cao.md`, nên chỉ cần điền số ở đó.

## 1. Dàn ý 14 slide

### Slide 1. Tên đề tài
- Hệ thống hỗ trợ giao tiếp hai chiều giữa ngôn ngữ ký hiệu Việt Nam và văn bản tiếng Việt
- Nhóm 10, học phần INT14151, giảng viên hướng dẫn TS. Hà Thị Thanh

**Lời nói:** "Nhóm em xây một ứng dụng Windows nhận diện từng ký hiệu qua webcam và tra clip ký hiệu từ chữ tiếng Việt."

### Slide 2. Bài toán và phạm vi
**Trình bày:** hai cột

- Có: nhận diện từng từ; chuỗi từ có khoảng nghỉ; tra cứu clip theo chữ; báo "chưa chắc" khi không đủ tin cậy
- Không có: dịch câu ký hiệu tự nhiên; đọc nét mặt, khẩu hình; thay người phiên dịch

**Lời nói:** "Nhóm em nói trước giới hạn: đây là nhận diện từ riêng lẻ. Bộ dữ liệu hiện có không có câu, nên nhóm không nhận là dịch câu."

### Slide 3. Hệ thống làm việc thế nào
**Trình bày:** sơ đồ

- Hình camera được xử lý trên máy, chỉ toạ độ được gửi tới API cùng máy

**Lời nói:** "Webcam được đổi thành toạ độ khớp tay và thân ngay trên máy. Mô hình chỉ nhìn toạ độ, không nhìn hình."

### Slide 4. Dữ liệu
**Trình bày:** số lớn

- **7.664** clip có nhãn trong VieSign-10K, gồm 1.182 nhãn
- **447** từ trong SI447, bộ dùng để so sánh các phương pháp
- **50** người ra dấu, mỗi người chỉ nằm ở một tập
- **10.553** tệp video, đọc được toàn bộ

**Lời nói:** "Người ở tập test không xuất hiện khi học. Cách chia này cho điểm thấp hơn nhưng gần thực tế hơn."

### Slide 5. Dữ liệu khó ở đâu
**Trình bày:** số lớn

- **4** clip học mỗi từ, tính theo trung vị
- **127/447** từ chỉ có một người thực hiện trong tập học
- **79,4%** clip test của tập 94 từ đến từ ba người

**Lời nói:** "Mỗi từ rất ít mẫu. Vì vậy nhóm dùng macro-F1 và không kết luận từ những chênh lệch nhỏ."

### Slide 6. Chống rò rỉ dữ liệu
- Mọi clip của người test bị chặn khỏi việc học, kể cả cho mô hình của app
- Ngưỡng chọn trên validation, test chỉ chấm sau khi khoá
- Mỗi lần chấm test được ghi nhật ký

**Lời nói:** "Nếu mô hình đã thấy người test, điểm sẽ đẹp giả. Nhóm chặn việc này bằng mã, không chỉ bằng quy ước."

### Slide 7. Tiền xử lý
**Trình bày:** ảnh ../desktop/mot-tu-dang-ghi.png

- 67 điểm: 25 điểm thân, 21 điểm mỗi tay
- Dời gốc về giữa vai, chia cho bề rộng vai
- Huấn luyện và app dùng cùng một mã

**Lời nói:** "Nhờ chuẩn hoá theo vai, người đứng gần hay xa camera cho dữ liệu tương đương."

### Slide 8. Bốn phương pháp
**Trình bày:** bảng Bốn phương pháp: Phương pháp, Cấu hình, Số lần chạy

- Mạng 0,5–0,7 triệu tham số, cùng ngân sách, ba seed

**Lời nói:** "SVM làm mốc. Ba mạng nhìn dữ liệu theo ba cách: thứ tự thời gian, mẫu cục bộ và quan hệ giữa các khớp."

### Slide 9. Kết quả nhận diện
**Trình bày:** bảng Bảng 2: Phương pháp, Macro-F1, Top-1, AUROC, FAR
**Trình bày:** bảng Bảng 1: Phương pháp, Macro-F1, Top-1, AUROC, FAR

- FAR: tỷ lệ clip ngoài từ vựng bị nhận nhầm. AUROC: khả năng phân biệt từ quen và từ lạ

**Lời nói:** "TCN cao nhất ở cả hai bảng. Với 94 từ, TCN chỉ hơn ST-GCN 0,014, nằm trong dao động giữa ba seed, nên nhóm không nói TCN chắc chắn tốt hơn. Với 447 từ, khoảng cách là 0,027, lớn hơn dao động."

### Slide 10. Lỗi và mô hình của app
**Trình bày:** bảng Bảng 3: Nhóm từ, Lớp có clip test, Macro-F1, Top-1

- Cặp hay nhầm (TCN, 94 từ, ba seed): chăm sóc → áo dài 13 lượt; trường cấp hai → trường cấp ba 12; tự lập → áo dài 11
- "bạn", "muốn", "ai" không có clip test; "nhà" học từ một người

**Lời nói:** "Ba từ này nhóm không có cơ sở để nói đúng bao nhiêu phần trăm, nên để trống thay vì ghi 0 hay đoán."

### Slide 11. Chuỗi ký hiệu và tra cứu
**Trình bày:** ảnh ../desktop/chuoi-xac-nhan.png

- Tách từ khi tay nghỉ khoảng nửa giây; người dùng sửa từng thẻ
- Tra cứu: khớp từ điển, rồi BM25, rồi embedding
- Phần không có trong từ điển được tô rõ

**Lời nói:** "Hệ thống không tự thêm hay đổi từ. Gợi ý gần nghĩa phải được người dùng xác nhận."

### Slide 12. Triển khai và giám sát
**Trình bày:** bảng 8.4 Độ trễ: Khâu, p50, p95

- Docker Compose: API, PostgreSQL + pgvector, MLflow, Prometheus, Grafana
- Bản lỗi tự lui về bản trước (đã thử với mô hình tổng hợp)

**Lời nói:** "Từ lúc nghỉ tay đến lúc hiện từ mất khoảng 0,57 giây, phần lớn là khoảng nghỉ cố ý chờ. Số này đo với video phát lặp, chưa đo với webcam. Trước khi thay bản đang chạy, script kiểm mã hash và chạy suy luận thử. Lỗi thì tự quay về bản cũ."

### Slide 13. Đạo đức, quyền riêng tư, khai báo AI
- Hình camera xử lý ngay trên máy: không gửi đi, không ghi lại, không lưu phiên
- Quyền từng clip chưa xác minh: chỉ phát trong demo cục bộ
- Phần lớn mã do công cụ AI viết, khai báo ở mục 13 của báo cáo

**Lời nói:** "Nhóm dùng AI để viết phần lớn mã. Phần nào thành viên đã đọc và giải thích được có ghi trong báo cáo."

### Slide 14. Giới hạn và hướng tiếp theo
**Trình bày:** hai cột

- Giới hạn: chưa có người biết ngôn ngữ ký hiệu kiểm chứng; ít người, ít mẫu; thiếu từ giao tiếp như "tôi", "không", "cảm ơn"
- Tiếp theo: làm việc với cộng đồng người Điếc; tìm dữ liệu có quyền rõ; thêm người và mẫu kiểm thử

**Lời nói:** "Bước tiếp theo quan trọng nhất là kiểm chứng với người dùng thật, không phải tăng số từ."

## 2. Kịch bản demo 5 phút

### Chuẩn bị trước 30 phút

1. Cắm sạc, đóng ứng dụng khác, mở Docker Desktop.
2. Khởi động dịch vụ và kiểm: `curl.exe http://127.0.0.1:8000/readyz` phải trả 200.
3. Mở app, chờ góc trạng thái báo đã nối API và hiện đúng gói `app_demo`.
4. Thử camera tại đúng chỗ đứng: thấy đủ hai vai và hai tay, ánh sáng từ phía trước.
5. Mở sẵn Grafana, video dự phòng và một clip tự quay để dùng nút **Chọn video…**.

**Chọn từ để demo** theo số mẫu học, không theo điểm test. Gợi ý: "xe máy" (16 clip học, 4 người), "giúp đỡ" (13, 4), "bệnh viện" (10, 4). Người demo tập theo clip trong tab Tra cứu. Ghi lại mọi lần thử khi tập dượt, kể cả lần sai. Không dùng clip của người thuộc tập test.

### Trình tự

| Thời gian | Thao tác | Lời nói |
|---|---|---|
| 0:00–0:30 | Chỉ trạng thái API và tên gói trong app | "App chỉ cho nhận diện khi phiên bản app và API khớp nhau." |
| 0:30–1:30 | Tab **Một từ**: F5, ra dấu "xe máy", F5, xác nhận | "App đưa ba ứng viên. Người dùng là người quyết định." |
| 1:30–2:00 | F5, để tay ngoài khung hình, F5 | "Không thấy tay thì app báo lý do, không đoán." |
| 2:00–2:30 | Ra một động tác ngoài từ vựng | "Mong đợi là 'chưa chắc'. Vẫn có thể nhận nhầm, tỷ lệ đo được là 18,8% số clip ngoài từ vựng." |
| 2:30–3:30 | Tab **Chuỗi ký hiệu**: hai từ, nghỉ rõ ở giữa, sửa một thẻ, xác nhận câu | "Câu chỉ được ghép từ các thẻ, app không tự thêm từ." |
| 3:30–4:30 | Tab **Tra cứu**: "mẹ đau bụng đi bệnh viện", rồi "tôi muốn uống nước" | "Câu đầu tìm đủ bốn cụm. Câu sau báo từ 'tôi' chưa có trong từ điển." |
| 4:30–5:00 | Mở Grafana, chỉ độ trễ và số lượt "chưa chắc" | "Đây là số liệu của chính phiên vừa chạy." |

Hai câu tra cứu đã được chạy thử với bộ khớp từ điển trên danh mục 7.664 clip ngày 24/12/2026. Câu "tôi không ăn cơm" cũng dùng được: app báo chưa hỗ trợ "tôi", "không" và "ăn".

**Kết quả sai khi demo** thì nói thẳng, làm lại một lần, rồi đi tiếp. Không thử nhiều lần để tìm lượt đúng.

### Khi có sự cố

| Sự cố | Dấu hiệu | Xử lý | Nếu vẫn hỏng |
|---|---|---|---|
| Camera bị chặn | "Windows đang chặn camera" | Bấm **Mở cài đặt camera**, bật cả hai quyền | Dùng **Chọn video…** với clip tự quay |
| Mất camera | Không có hình | Cắm lại, tắt rồi bật camera; có camera thứ hai thì đặt `SIGNORA_CAMERA=1` và mở lại app | Dùng **Chọn video…** |
| API không chạy | "Chưa có API" | Chạy lại Compose; app tự nối lại mỗi 5 giây | Mở video dự phòng |
| API chưa có mô hình | `/readyz` trả 503 | Chạy `scripts\rollback.ps1` về bản trước | Demo tab Tra cứu, vẫn chạy khi chưa có mô hình |
| Lệch phiên bản | "API không tương thích" | Mở đúng app đi cùng bản phát hành | Video dự phòng |
| Gợi ý theo nghĩa hỏng | Không có gợi ý gần nghĩa | Tiếp tục, khớp từ điển và BM25 vẫn chạy | |
| Mất Internet | | Không ảnh hưởng, mọi dịch vụ chạy trên máy | |
| App đóng đột ngột | | Mở lại; xem `%LOCALAPPDATA%\Signora\loi.log` sau buổi demo | Video dự phòng |

Khi dùng video dự phòng phải nói rõ đó là video quay sẵn, ngày quay và phiên bản. Dành tối đa 30 giây để sửa mỗi sự cố.

## 3. Câu hỏi hội đồng có thể hỏi

### Dữ liệu và đánh giá

**Độ chính xác bao nhiêu?**
Tốt nhất là TCN. Với 94 từ: macro-F1 0,636, Top-1 0,668, đo trên 253 clip của 6 người chưa gặp. Với 447 từ: 0,337 và 0,389, trên 887 clip của 12 người. Mô hình trong app có Top-1 0,648 trên 94 từ lõi; khi nó chịu trả lời thì đúng 90,5%, nhưng nó chỉ trả lời 46,7% số clip.

**Sao điểm thấp hơn nhiều bài báo?** 
Các bài khác thường khác về dữ liệu, số từ và cách chia, nên không so trực tiếp được. Tập của nhóm có trung vị 4 clip học mỗi từ và test trên người chưa gặp.

**Làm sao chắc không rò rỉ dữ liệu test?**
Ba tập không có người chung. Mã chặn clip của người test khi học và chọn ngưỡng. Nhóm so mã hash để tìm tệp trùng và không thấy cặp nào nối người test với người khác. Hình cùng nguồn nhưng khác tệp thì phải xem tay. An đã xem tay các cặp nghi ngờ và bỏ một clip khỏi validation vì cùng lần quay với một clip test. Không loại trừ được hết trường hợp một người mang hai mã.

**Sao có cặp trùng mà vẫn giữ?**
35 cặp ở train, 20 ở validation, 5 ở test, đều nằm trong cùng một tập. Nhóm giữ nguyên bộ công bố để so sánh được, và ghi rõ trong thẻ dữ liệu.

**Mười từ thêm vào có làm đẹp kết quả không?**
Không. Chúng chỉ có trong mô hình của app và được báo cáo riêng. Hai bảng so sánh chỉ dùng SI447.

**Vì sao "bạn", "muốn", "ai" không có điểm?**
Không có clip test hợp lệ của ba từ này. Ghi 0 hay ước lượng đều sai.

**Chênh lệch giữa hai mô hình có ý nghĩa không?**
Nhóm chạy ba seed và báo độ lệch. Tập test ít người, nên độ lệch giữa seed chưa phản ánh hết sai số. Nhóm chưa kiểm định thống kê.

### Mô hình

**Sao không dùng Transformer hay học từ ảnh?**
Với ít mẫu, mô hình lớn dễ quá khớp, và học từ ảnh dễ dựa vào nền hoặc người. Nhóm chưa thử hai hướng này nên không khẳng định chúng kém hơn.

**So sánh có công bằng không?**
Ba mạng cùng dữ liệu, cùng ngân sách, mỗi mạng một cấu hình cố định. SVM được dò 20 cặp tham số. Đây là điểm chưa cân bằng và đã ghi trong báo cáo.

**Điểm mô hình 0,9 nghĩa là đúng 90%?**
Không. Điểm chưa được hiệu chuẩn, chỉ dùng để so với ngưỡng.

**Ngưỡng "chưa chắc" chọn thế nào?**
Trên validation, để nhận đúng nhiều mà ít nhận nhầm từ lạ. Với app, nếu phần dữ liệu để chọn quá nhỏ thì ngưỡng được ghi là `heuristic`. Lần này ngưỡng của app chọn được trên validation, với 40 clip của 5 người, không có clip nào của mười từ bổ sung.

**Vì sao không dùng nét mặt?**
Mô hình chính chưa dùng điểm mặt. Nét mặt có mang nghĩa, nên đây là giới hạn thật. Nhóm chưa đo ảnh hưởng.

### Hệ thống

**Dịch được câu chưa?**
Chưa. App tách từ theo khoảng nghỉ rồi ghép theo thứ tự ra dấu. Ngữ pháp ngôn ngữ ký hiệu khác tiếng Việt, nên chuỗi ghép không phải bản dịch.

**Đo tách từ trên dữ liệu ghép thì có đáng tin không?**
Chỉ một phần. Mốc tham chiếu dùng cùng phép đo với bộ tách nên kết quả có thể lạc quan. Kiểm độc lập là video tự quay. Nhóm chưa quay, và đã khoá kết quả mà không có phần này. F1 ranh giới trên chuỗi tổng hợp là 0,838.

**Vì sao cần Docker và cơ sở dữ liệu vector cho bài toán nhỏ?**
Với 1.182 nhãn, tìm trong bộ nhớ cũng đủ nhanh. Nhóm dùng pgvector để danh mục, vector và phiên bản nằm cùng một chỗ, và để đáp ứng phần vận hành của đề tài. Với quy mô này, đó không phải lựa chọn bắt buộc về hiệu năng.

**CD đã tự động chưa?**
Chưa bật. Triển khai chạy bằng một lệnh, có kiểm và tự lui bản. Runner tự động cần giới hạn quyền trước, vì nó chạy trên máy đang giữ dữ liệu.

**Người khác cài được không?**
Bản `.exe` không cần Python, nhưng máy cần kết nối tới API. [CẦN ĐIỀN: kết quả thử trên Windows sạch].

### Đạo đức và quá trình làm

**Nhóm có quyền dùng video này không?**
Bộ dữ liệu công khai trên Zenodo, nhưng quyền từng video gốc chưa được xác minh. Nhóm chỉ phát cục bộ trong demo học tập và không phân phối lại.

**Đã hỏi người Điếc chưa?**
Chưa. Vì vậy nhóm không kết luận sản phẩm có ích trong giao tiếp thật.

**AI viết bao nhiêu phần? Các em có hiểu không?**
Phần lớn mã do AI viết. [CẦN ĐIỀN: mỗi người nêu phần mình đã đọc và giải thích được, khớp bảng ở mục 13 của báo cáo]. Phần chưa hiểu thì nói là chưa hiểu.

**Mỗi người làm gì?**
[CẦN ĐIỀN: theo mục 14 của báo cáo, đúng thực tế].

**Làm lại từ đầu thì đổi gì?**
[CẦN ĐIỀN: ý kiến của nhóm]. Gợi ý: tìm người biết ngôn ngữ ký hiệu và xem tay dữ liệu sớm hơn, vì hai việc này chặn nhiều việc nhất.
