# Báo cáo dự án: Hệ thống hỗ trợ giao tiếp hai chiều giữa ngôn ngữ ký hiệu Việt Nam và văn bản tiếng Việt

| | |
|---|---|
| Học phần | Phát triển các hệ thống thông minh (INT14151), Học viện Công nghệ Bưu chính Viễn thông |
| Nhóm | Nhóm 10 |
| Thành viên A | Phạm Việt An (trưởng nhóm), MSSV [CẦN ĐIỀN: chép từ Action Plan] |
| Thành viên B | Nguyễn Đăng Dương, MSSV [CẦN ĐIỀN: chép từ Action Plan] |
| Lớp | [CẦN ĐIỀN: chép từ Action Plan] |
| Giảng viên hướng dẫn | TS. Hà Thị Thanh |
| Ngày nộp | [CẦN ĐIỀN: chờ xác nhận hạn, xem yeu-cau-hoc-phan.md] |

> **Bản nháp, trạng thái ngày 25/12/2026.** Mô hình đã huấn luyện, khoá và chấm test trên dữ liệu thật. Ô ghi **NOT VERIFIED** là chưa đo; tên tệp sẽ cung cấp số liệu ghi ngay cạnh bảng. Xoá khung này khi nộp.

## Tóm tắt

Đề tài xây dựng một ứng dụng Windows có hai chức năng. Chức năng thứ nhất nhận diện từng ký hiệu trước camera và hiện từ tiếng Việt tương ứng. Chức năng thứ hai nhận văn bản tiếng Việt và tìm clip ký hiệu cho từng từ. Nhóm so sánh bốn phương pháp nhận diện (SVM, GRU, TCN, ST-GCN) trên bộ SI447 của VieSign-10K [1], trong đó người ở tập kiểm thử không xuất hiện khi huấn luyện.

Hệ thống nhận diện **từ riêng lẻ**. Chế độ chuỗi yêu cầu người dùng nghỉ giữa các từ, sau đó ghép từ bằng quy tắc. Đây không phải là dịch câu ký hiệu tự nhiên. Nhóm cũng chưa có người biết ngôn ngữ ký hiệu tham gia kiểm chứng.

Kết quả chính: TCN có điểm trung bình cao nhất ở cả hai bảng. Trên 94 từ, TCN đạt macro-F1 0,636 và Top-1 0,668 (253 clip, 6 người chưa gặp); trên 447 từ là 0,337 và 0,389 (887 clip, 12 người). ST-GCN nhỏ bám sát, và ở tập 94 từ chênh lệch nằm trong dao động giữa ba seed. Khả năng từ chối từ lạ còn yếu: mô hình của ứng dụng vẫn nhận nhầm 18,8% clip ngoài từ vựng.

Báo cáo theo mười bước của quy trình khoa học dữ liệu ở chương 3 của học phần [3].

---

## 1. Hiểu bài toán (Business understanding)

### Vấn đề

Người không biết ngôn ngữ ký hiệu khó hiểu thông điệp được diễn đạt bằng tay và cơ thể. Nhóm tìm hiểu xem một laptop có webcam, không cần găng tay hay cảm biến, hỗ trợ được việc này tới đâu.

### Mục tiêu và phạm vi

| Trong phạm vi | Ngoài phạm vi |
|---|---|
| Nhận diện một ký hiệu từ camera hoặc tệp video | Dịch câu ký hiệu liên tục |
| Chuỗi ký hiệu có khoảng nghỉ rõ giữa các từ | Ngữ pháp, biểu cảm khuôn mặt, khẩu hình |
| Báo "chưa chắc" khi không đủ tin cậy | Thay thế người phiên dịch |
| Tra cứu clip ký hiệu theo từ, cụm từ | Sinh ký hiệu mới hoặc avatar |
| Chạy cục bộ trên laptop Windows | Triển khai công khai trên Internet |

### Câu hỏi nghiên cứu

Bốn câu hỏi lấy từ Action Plan, mục 1.5.

| Câu hỏi | Cách trả lời | Trả lời |
|---|---|---|
| Thông tin chuyển động phân biệt các lớp SI447 tới đâu? | So bốn phương pháp trên cùng mẫu, cách chia và bộ điểm | Một phần: tốt nhất là TCN, macro-F1 0,337 trên 447 từ và 0,636 trên 94 từ (mục 8.1) |
| Mô hình hoạt động thế nào với người chưa gặp? | Test có người tách biệt với train và validation | Rất khác nhau theo người: Top-1 của TCN trên 94 từ từ 0,361 đến 0,808 ở năm người có từ 12 clip (mục 8.1) |
| Gặp ký hiệu ngoài từ vựng, hệ thống có biết từ chối không? | Đo tỷ lệ nhận nhầm trên các từ ngoài từ vựng | Chưa đủ tốt: AUROC khoảng 0,7 với 94 từ và 0,6 với 447 từ (mục 8.1) |
| Ứng dụng có phản hồi kịp không? | Đo từng khâu với API và mô hình thật | Có trên máy thử: hiện từ sau 0,57 giây (p50) kể từ lúc nghỉ tay (mục 8.4). Chưa đo với webcam |

Nhóm không đặt trước một con số độ chính xác, vì chưa có cơ sở để hứa.

## 2. Cách tiếp cận (Analytic approach)

Chiều ký hiệu sang chữ là **bài toán phân loại có từ chối**. Một đoạn video được đổi thành chuỗi toạ độ điểm mốc của thân và hai tay, rồi mô hình chọn một từ trong danh sách hoặc báo chưa chắc.

Chiều chữ sang ký hiệu là **bài toán truy xuất thông tin**. Hệ thống khớp chính xác trước, sau đó mới gợi ý theo từ khoá (BM25 [13]) và theo nghĩa (embedding, mô hình E5 đa ngữ [14]).

| Quyết định | Lý do | Đánh đổi |
|---|---|---|
| Dùng điểm mốc thay cho ảnh | Ít dữ liệu; mô hình nhỏ; bớt phụ thuộc nền và quần áo | Lỗi của bộ trích điểm truyền sang mô hình |
| So một phương pháp cổ điển với ba mạng | Với ít mẫu, mạng sâu chưa chắc hơn SVM | Tốn thêm công huấn luyện |
| Chia dữ liệu theo người | Người dùng thật là người mô hình chưa gặp | Điểm thấp hơn cách chia ngẫu nhiên |
| Chuỗi có khoảng nghỉ | Không có dữ liệu câu | Người dùng phải ra dấu chậm và có nghỉ |

Bốn mô hình đại diện cho bốn cách nhìn dữ liệu: đặc trưng thống kê (SVM [9]), thứ tự thời gian (GRU [10]), mẫu cục bộ theo thời gian (TCN [11]), quan hệ giữa các khớp (ST-GCN [12]).

## 3. Yêu cầu dữ liệu (Data requirements)

| Yêu cầu | Lý do | Dữ liệu hiện có |
|---|---|---|
| Video một ký hiệu, có nhãn tiếng Việt | Học có giám sát | Đạt: 7.664 clip có nhãn |
| Có mã người thực hiện | Chia theo người | Đạt |
| Nhiều người cho mỗi từ | Tổng quát hoá | **Không đạt** ở nhiều lớp: 127/447 lớp train chỉ có một người |
| Có từ giao tiếp cơ bản | Dùng được khi giao tiếp | **Thiếu**: không có "tôi", "không", "cảm ơn" |
| Có câu liên tục | Dịch câu | **Không có**, nên loại khỏi phạm vi |
| Quyền sử dụng rõ | Phát clip, chia sẻ | **Chưa xác minh** theo từng clip |

## 4. Thu thập dữ liệu (Data collection)

Nhóm dùng bộ công khai **VieSign-10K** [1] (Zenodo, record 23610105), video gốc từ YouTube và QIPEDC [2]. Nhóm không quay thêm dữ liệu huấn luyện.

- VSL400 [4]: đã xin quyền ngày 25/11/2026, chưa được duyệt, không dùng.
- Multi-VSL [5]: bản đầy đủ và điều khoản chưa công khai, không dùng.
- Video tự quay của hai thành viên: chỉ để đo ranh giới khoảng nghỉ. **Chưa quay** (SN-029).

Các tệp trong `data/` là bản gốc, chỉ đọc. Mã SHA-256 của từng tệp nằm trong `manifests/viesign/inventory.csv`.

## 5. Tìm hiểu dữ liệu (Data understanding)

Nguồn: [báo cáo audit](../data/viesign-audit.md), `manifests/*.csv`.

### Kiểm kê

| Chỉ số | Giá trị |
|---|---|
| Số tệp / dung lượng | 10.553 / 6,25 GB |
| Đọc được | 10.553/10.553 |
| Thời lượng nhỏ nhất / trung vị / lớn nhất | 0,2 / 3,37 / 17,48 giây |
| Có nhãn | 7.664 clip, 1.182 nhãn |
| Trùng từng byte | 364 cặp |
| Trùng byte nhưng khác nhãn | 3 cặp |

Trên máy nhóm có nhiều hơn 38 tệp so với số 10.515 mà bộ dữ liệu công bố. Nhóm chưa giải thích được phần dư này.

### Phân bố mẫu

| Chỉ số | 447 lớp: train | 447 lớp: test | 94 lớp: train | 94 lớp: test |
|---|---|---|---|---|
| Clip mỗi lớp (nhỏ nhất / trung vị / lớn nhất) | 1 / 4 / 22 | 1 / 2 / 8 | 6 / 8 / 19 | 2 / 2 / 6 |
| Lớp chỉ có một người | 127 | 409 | 0 | 81 |
| Clip thuộc ba người nhiều nhất | 39,6% | 67,4% | 47,4% | 79,4% |

Bảng này dẫn tới ba nhận định dùng khi đọc kết quả:

1. **Mất cân bằng.** Lớp nhiều nhất có 22 clip, lớp ít nhất có 1. Vì vậy chỉ số chính là macro-F1, không phải độ chính xác chung.
2. **Điểm từng lớp dao động mạnh.** Một lớp có 2 clip test chỉ có thể đạt độ nhớ 0%, 50% hoặc 100%.
3. **Test ít người.** Ở bảng 94 lớp, ba người chiếm gần 80% số clip test. Kết quả chưa đại diện cho người dùng nói chung.

### Thiên lệch

Nhiều lớp là danh từ: đồ vật, con vật, món ăn. Video quay ổn định, khác webcam. Metadata không cho biết vùng miền, nên nhóm không kết luận gì về biến thể địa phương.

## 6. Chuẩn bị dữ liệu (Data preparation)

### Chia tập

Ô trong bảng là số clip / số lớp / số người.

| Tập | Mục đích | Train | Validation | Test |
|---|---|---|---|---|
| evaluation-447 | So sánh chính thức | 2.344 / 447 / 25 | 1.020 / 447 / 13 | 887 / 447 / 12 |
| evaluation-subset | So sánh khi lớp có đủ mẫu hơn | 859 / 94 / 20 | 318 / 94 / 9 | 253 / 94 / 6 |
| app-demo | Mô hình của ứng dụng | 847 / 104 / 18 | 88 / 39 / 11 | 270 / 101 / 6 |

- `evaluation-447` giữ cách chia VieSign công bố, chỉ bỏ một clip validation mà An kết luận là cùng lần quay với một clip test. Theo mã người của VieSign, ba tập không có người chung.
- `evaluation-subset` chọn lớp theo số clip (ít nhất 6 train, 2 validation, 2 test), chốt trước khi huấn luyện.
- `app-demo` thêm mười từ thông dụng hơn: bạn, muốn, uống, khỏe, học, nhà, bệnh viện, đau, chào, ai. Kết quả của tập này báo cáo riêng.

**Chống rò rỉ.** `ml/data/guards.py` chặn mọi clip của người thuộc test khỏi việc học, chuẩn hoá và chọn ngưỡng, kể cả với mô hình của ứng dụng. Test chỉ được chấm sau khi khoá danh sách mô hình, và mỗi lần chấm được ghi vào nhật ký.

### Trích điểm mốc

MediaPipe [6] phiên bản 1.2.3, bộ Holistic Landmarker [7], [8], trích điểm từ từng frame. Mô hình dùng 67 điểm: 25 điểm thân và 21 điểm mỗi tay. Huấn luyện và ứng dụng gọi cùng một mã.

| Chỉ số trên 56 clip train/validation (7.052 frame) | Giá trị |
|---|---|
| Frame thấy thân | 99,8% |
| Frame thấy ít nhất một tay / hai tay | 67,4% / 32,6% |
| Tốc độ với 4 tiến trình | 97,9 frame/giây |

Nguồn: `scripts/extract_batch.py benchmark`, 24/12/2026. Khoảng một phần ba số frame không thấy tay nào; một phần là lúc tay hạ đầu và cuối clip, nhóm chưa tách riêng phần do bộ trích điểm bỏ sót.

Bảng trên là lượt đo thử. Sau đó nhóm trích toàn bộ 7.604/7.604 clip có nhãn và đã gán người ký, gồm 697.578 frame (6,95 giờ video), không clip nào lỗi. Đọc lại toàn bộ tệp, mã hash khớp manifest.

Phần SI447 cho thấy ba tập khác nhau rõ về độ phủ tay:

| Tập | Clip | Người ký | Frame thấy ít nhất một tay |
|---|---|---|---|
| train | 2.344 | 25 | 48,7% |
| val | 1.021 | 13 | 56,4% |
| test | 887 | 12 | 78,5% |

Tỷ lệ này gồm cả lúc tay nghỉ hoặc ra ngoài khung, nên không phải tỷ lệ lỗi của bộ trích. Tập test thấy tay nhiều hơn train, nên điểm test có thể không phản ánh các video khó thấy tay. Có 8 clip SI447 (4 train, 4 val) không thấy tay ở mọi frame.

Nguồn: `docs/data/keypoint-cache.md`.

### Tiền xử lý

1. Điểm không tin cậy được đánh dấu, không dùng để tính.
2. Dời gốc về giữa hai vai, chia cho bề rộng vai. Người đứng gần hay xa camera cho toạ độ tương đương.
3. Bỏ đoạn đầu và cuối không thấy tay.
4. Lấy mẫu lại theo thời gian thật: 32 mốc cho SVM, 64 mốc cho mạng. Khoảng mất điểm dài hơn 400 ms để trống, không tự điền.
5. Từ chối đoạn quá ngắn, quá dài, không thấy vai hoặc không thấy tay.

Giá trị thiếu chỉ được nội suy ở khoảng ngắn. Điền khoảng dài sẽ tạo ra chuyển động không có thật.

## 7. Xây dựng mô hình (Modeling)

### Bốn phương pháp

| Phương pháp | Cấu hình | Số lần chạy |
|---|---|---|
| SVM nhân RBF | 1.029 đặc trưng, PCA tối đa 128 chiều, dò 20 cặp tham số | 1 (tất định) |
| GRU | hai chiều, 1 lớp, 128 đơn vị | 3 seed |
| TCN | 5 khối tích chập giãn, 128 kênh | 3 seed |
| ST-GCN nhỏ | 6 khối, 48 và 96 kênh, đồ thị 67 khớp | 3 seed |

SVM dùng thư viện scikit-learn [17]; ba mạng viết bằng PyTorch [18]. Cấu hình đầy đủ: `configs/experiment.json` và [recognition.md](../models/recognition.md).

### Chống quá khớp

Trung vị chỉ có 4 clip train mỗi lớp, nên quá khớp là rủi ro lớn nhất. Nhóm dùng mạng nhỏ (0,5–0,7 triệu tham số), dropout, weight decay, label smoothing và dừng sớm theo validation. Tăng cường dữ liệu gồm xoay nhẹ, co giãn, nhiễu, cắt thời gian và che tạm một tay. Nhóm **không lật ngang**, vì lật sẽ đổi tay trái thành tay phải.

### So sánh công bằng

Ba mạng dùng chung ngân sách: tối đa 200 epoch, dừng sớm sau 40 epoch không cải thiện, lô 64. SVM được dò tham số còn mạng dùng cấu hình cố định; đây là khác biệt cần nhớ khi so sánh.

### Từ chối

Ngưỡng được chọn trên validation, sao cho nhận đúng nhiều từ trong danh sách mà ít nhận nhầm từ ngoài danh sách. Điểm của mô hình **chưa được hiệu chuẩn**, nên ứng dụng ghi rõ đó là "điểm mô hình", không gọi là xác suất đúng.

### Trạng thái

Ngày 25/12/2026, sau khi An xem tay và duyệt cổng dữ liệu SN-003, nhóm huấn luyện đủ 21 lần chạy trong khoảng 2 giờ 50 phút trên RTX 5060 Laptop 8 GB, không lần nào lỗi. Kiến trúc của ứng dụng là TCN vì có macro-F1 validation trung bình cao nhất trên 94 từ (0,646; GRU 0,607; ST-GCN 0,535; SVM 0,433). Cả 21 mô hình được khoá trước khi mở tập test, và phần nhận diện của test chỉ chấm một lần.

## 8. Đánh giá (Evaluation)

### 8.1 Nhận diện từng từ

Nguồn: `D:/signora-derived/runs/test/tables.md` và `results.json`, sinh bởi `python -m ml.eval.score_test`. Ba mạng ghi trung bình và độ lệch qua ba seed.

- **FAR**: tỷ lệ clip ngoài từ vựng bị nhận nhầm thành một từ.
- **Coverage**: tỷ lệ clip trong từ vựng được nhận, không bị báo "chưa chắc".
- Macro-F1 và Top-1 tính trước khi áp ngưỡng từ chối. Clip không qua được bước tiền xử lý vẫn tính là sai.

**Bảng 1. SI447, 447 lớp, 887 clip test, 12 người**

| Phương pháp | Macro-F1 | Top-1 | AUROC | FAR | Coverage | Đúng trong phần nhận |
|---|---|---|---|---|---|---|
| SVM RBF | 0,169 | 0,232 | 0,521 | 0,000 | 0,003 | 0,000 |
| GRU (3 seed) | 0,276 ± 0,007 | 0,334 ± 0,003 | 0,595 ± 0,011 | 0,051 ± 0,026 | 0,152 ± 0,016 | 0,700 ± 0,048 |
| TCN (3 seed) | 0,337 ± 0,008 | 0,389 ± 0,012 | 0,588 ± 0,007 | 0,074 ± 0,011 | 0,167 ± 0,017 | 0,774 ± 0,038 |
| ST-GCN nhỏ (3 seed) | 0,310 ± 0,007 | 0,374 ± 0,001 | 0,600 ± 0,013 | 0,098 ± 0,012 | 0,220 ± 0,021 | 0,733 ± 0,019 |

**Bảng 2. Tập con 94 lớp, 253 clip test, 6 người**

| Phương pháp | Macro-F1 | Top-1 | AUROC | FAR | Coverage | Đúng trong phần nhận |
|---|---|---|---|---|---|---|
| SVM RBF | 0,339 | 0,407 | 0,482 | 0,000 | 0,000 | không có |
| GRU (3 seed) | 0,530 ± 0,019 | 0,568 ± 0,020 | 0,697 ± 0,006 | 0,213 ± 0,012 | 0,497 ± 0,016 | 0,765 ± 0,073 |
| TCN (3 seed) | 0,636 ± 0,044 | 0,668 ± 0,027 | 0,711 ± 0,015 | 0,161 ± 0,109 | 0,453 ± 0,115 | 0,894 ± 0,026 |
| ST-GCN nhỏ (3 seed) | 0,622 ± 0,020 | 0,650 ± 0,020 | 0,696 ± 0,006 | 0,152 ± 0,010 | 0,433 ± 0,057 | 0,894 ± 0,009 |

**Bảng 3. Mô hình ứng dụng, 270 clip test, 6 người.** Không so với bảng 1 và 2.

| Nhóm từ | Lớp có clip test | Macro-F1 | Top-1 |
|---|---|---|---|
| 94 từ lõi | 94/94 | 0,608 | 0,648 |
| 10 từ bổ sung | 7/10 | 0,560 | 0,588 |

Ba từ **bạn, muốn, ai không có clip test**, nên không có điểm. Từ **nhà** học từ một người duy nhất.

Trên 270 clip trong từ vựng và 426 clip ngoài từ vựng, mô hình ứng dụng có AUROC 0,684. Ở ngưỡng đã khoá, nó nhận 46,7% clip trong từ vựng và đúng 90,5% trong số đó, nhưng cũng nhận nhầm 18,8% clip ngoài từ vựng.

**Đọc kết quả.**

- **TCN và ST-GCN gần nhau.** Trên 94 từ, TCN hơn 0,014 macro-F1, nhỏ hơn độ lệch giữa ba seed (0,044), nên chưa thể nói TCN tốt hơn. Trên 447 từ, TCN hơn 0,027, lớn hơn dao động giữa seed, nhưng ST-GCN lại hơn ở một số người. Nhóm chưa kiểm định thống kê.
- **Thứ hạng đổi giữa validation và test.** ST-GCN đứng thứ ba trên validation (0,535) nhưng gần ngang TCN trên test (0,622). Hai tập ít người và có độ phủ tay khác nhau (mục 15).
- **Số từ tăng thì điểm giảm mạnh.** Cùng TCN, macro-F1 từ 0,636 (94 từ) xuống 0,337 (447 từ).
- **Từ chối của SVM không dùng được.** Khoảng cách điểm giữa hai lớp đầu của SVM một-đối-một gần như luôn bằng một phiếu, nên không phân biệt được từ quen với từ lạ (AUROC 0,48 và 0,52). Quy tắc này đã chốt trước khi chạy nên được giữ nguyên. Macro-F1 và Top-1 không bị ảnh hưởng.

**Các cặp hay nhầm** của TCN trên 94 từ, cộng ba seed: chăm sóc thành áo dài (13 lượt), trường cấp hai thành trường cấp ba (12), tự lập thành áo dài (11), ông ngoại thành áo phông (9). Có 12/94 từ sai hết ở cả ba seed, mỗi từ chỉ có 2–4 clip test của một người. Trên 447 từ, 197 từ có F1 bằng 0 ở cả ba seed.

**Theo người.** TCN trên 94 từ đạt Top-1 0,808 với người 12 (66 clip) và 0,738 với người 11 (56 clip), nhưng chỉ 0,479 với người 10 (39 clip) và 0,361 với người 21 (12 clip). Vì vậy một con số trung bình không nói được hệ thống sẽ đúng bao nhiêu với một người mới. Bảng đầy đủ: `per_signer.csv`.

### 8.2 Tách từ trong chuỗi

Chuỗi thử được ghép từ clip đơn: 60 chuỗi mỗi tập, 2–5 từ, nghỉ 700–1.500 ms. Cách đặt mốc tham chiếu dùng cùng phép đo tốc độ với bộ tách, nên kết quả **có thể lạc quan**.

| Phép đo | Chuỗi tổng hợp, SI447 | Chuỗi tổng hợp, app | Video tự quay |
|---|---|---|---|
| Số từ | 215 | 216 | chưa quay |
| F1 ranh giới (dung sai 300 ms) | 0,838 | 0,831 | NOT VERIFIED |
| Từ bị cắt thừa / gộp / bỏ sót | 30 / 3 / 0 | 32 / 3 / 0 | NOT VERIFIED |
| WER trên chuỗi tổng hợp (TCN) | 0,682 ± 0,099 | 0,727 | không áp dụng |

Nguồn: `python -m ml.sequences.evaluate --role test`, kết quả lưu ở `D:/signora-derived/runs/test/sequences/`. Cấu hình nằm trong bundle đã freeze (từ `configs/segmentation-<nhánh>.json`, nếu đã khoá). Ngưỡng được chọn trên chuỗi tổng hợp của validation, nơi F1 là 0,905 (SI447) và 0,923 (app); test thấp hơn ở cả hai. Lỗi chính là cắt thừa: một từ có chỗ giữ tay bị tách đôi, sinh thêm từ sai. WER cao vì cộng cả lỗi tách, lỗi nhận diện và thẻ "chưa chắc".

### 8.3 Tra cứu

Bộ thử có 110 truy vấn, chia đôi thành phần chỉnh ngưỡng và phần kiểm thử. Truy vấn và đáp án mong đợi **do công cụ AI soạn, An chưa duyệt**. Bộ thử đo việc tra từ, không đo chất lượng dịch.

Kết quả trên phần kiểm thử: 34 truy vấn khái niệm, 9 truy vấn ngoài danh mục.

| Cách tìm | Top-1 | Recall@5 | Recall@5 sau ngưỡng | Từ chối đúng từ ngoài danh mục |
|---|---|---|---|---|
| Khớp từ điển | 10/34 | 10/34 | 10/34 | 9/9 |
| BM25 (thư viện rank_bm25 [15]) | 24/34 | 26/34 | 23/34 | 9/9 |
| Embedding (e5-small [14]) | 21/34 | 22/34 | 20/34 | 9/9 |
| Dịch vụ, không embedding | 23/34 | không đo | 23/34 | 9/9 |
| **Dịch vụ, có e5-small (đang dùng)** | **24/34** | không đo | **24/34** | 9/9 |

Hai dòng dịch vụ là số của **lần chấm đầu tiên**. Lần chấm đó lộ một lỗi logic; sửa xong recall@5 của bản đang dùng là 25/34, nhưng số này không còn độc lập với tập kiểm thử nên không dùng làm kết quả.

Embedding chỉ thêm được một truy vấn so với khi không dùng. Tập nhỏ, nên chưa kết luận được là embedding có ích. Điểm yếu rõ nhất là **từ đồng nghĩa: chỉ đúng 1/10**.

Nguồn: `docs/retrieval/danh-gia-tra-cuu.md`, sinh từ `python -m ml.retrieval_eval.run --split test` (SN-021).

### 8.4 Độ trễ

| Khâu | p50 | p95 |
|---|---|---|
| Trích điểm mỗi frame (23.657 frame) | 21,3 ms | 22,8 ms |
| Chờ xác nhận khoảng nghỉ (cấu hình 500 ms) | 500,1 ms | 635,4 ms |
| Tính toán sau khi chốt nghỉ | 66 ms | 92 ms |
| **Chuỗi: từ đầu khoảng nghỉ đến lúc thẻ hiện** | **573 ms** | **706 ms** |
| **Một từ: từ lúc bấm Kết thúc đến lúc hiện kết quả** | **27 ms** | **31 ms** |

Phần lớn thời gian là khoảng nghỉ 500 ms mà bộ tách từ cố ý chờ. Trong phần tính toán, chuẩn hoá mất 4,3 ms và suy luận 2,1 ms (p50). RAM đỉnh: ứng dụng 982 MB, API 705 MB.

Cách đo: máy cố định, một yêu cầu mỗi lần, bỏ 5 lượt làm nóng, 100 lượt hợp lệ trên 110 kết quả ở đường chuỗi và trên 218 ở đường một từ. Các lượt bị loại đều do API trả "không thấy đủ bàn tay", vì script bắt đầu ghi ở thời điểm bất kỳ của video. Ứng dụng chạy từ mã nguồn với API và mô hình thật trong Docker.

**Nguồn hình là video ghép từ 12 clip huấn luyện của một người**, phát lặp như camera, không phải webcam. Độ trễ của camera và màn hình không nằm trong số này. Đây là số tốc độ, không phải số độ chính xác. Trên máy lúc đó còn khoảng 10 container khác không thuộc dự án.

Nguồn: `D:/signora-derived/latency/20261225T102333Z-official-video.md` (mã `bd1e4d1`). Hai lượt trước không dùng: một lượt thiếu mẫu và một lượt bị dừng, do cửa sổ đo bị thu nhỏ. Định nghĩa từng khâu ở `docs/ops/do-tre.md`.

Số tham khảo khi chọn bộ trích điểm (SN-001, 12 clip, chạy một mình): Holistic trung vị 21,1 ms/frame, p95 25,6 ms. Đây không phải độ trễ của ứng dụng.

### 8.5 Bốn câu hỏi của chương 3

| Câu hỏi | Trả lời |
|---|---|
| Huấn luyện có thành công chưa? | Có: 21/21 lần chạy xong; mọi phương pháp hơn xa đoán ngẫu nhiên (khoảng 0,011 Top-1 với 94 từ) |
| Thành công tới đâu? | Đủ cho bản trình diễn có người xác nhận, chưa đủ để dùng tự động (bảng 1–3) |
| Khi nào dừng? | Khi macro-F1 validation không tăng sau 40 epoch |
| Khi nào cập nhật? | Khi có thêm người, thêm mẫu, hoặc đổi bộ trích điểm. Không cập nhật theo điểm test |

## 9. Triển khai (Deployment)

![Sơ đồ hệ thống: ứng dụng Windows gửi toạ độ và văn bản tới các dịch vụ trong Docker trên cùng máy](so-do-he-thong.png)

*Sơ đồ hệ thống. Ứng dụng và dịch vụ chạy trên cùng một laptop, app chỉ gửi toạ độ và văn bản tới API.*

Sơ đồ từng luồng: [architecture.md](../architecture.md).

### Ứng dụng

Ứng dụng Windows viết bằng PySide6 [19], có ba màn hình.

| Màn hình | Chức năng |
|---|---|
| Một từ | Ghi từ camera hoặc chọn video, xem ba ứng viên, xác nhận hoặc làm lại |
| Chuỗi ký hiệu | Mỗi từ thành một thẻ; sửa, xoá, làm lại từng thẻ; ghép câu và xác nhận |
| Tra cứu | Nhập văn bản, xem clip từng từ, phần chưa hỗ trợ được tô rõ |

![Màn hình một từ](../desktop/mot-tu-ket-qua.png)

*Ảnh chụp từ ứng dụng thật, dùng API giả và hình que tổng hợp. Từ và điểm trong ảnh không phải kết quả mô hình.*

### Dịch vụ

| Thành phần | Vai trò |
|---|---|
| FastAPI [20] | Nhận toạ độ, suy luận, tra cứu, phát clip |
| PostgreSQL [21] + pgvector [16] | Danh mục 7.664 clip và vector của nhãn |
| MLflow [22] | Lưu lần chạy và mô hình |
| Prometheus [23], Grafana [24] | Độ trễ, lỗi, tỷ lệ "chưa chắc" |

Các dịch vụ chạy bằng Docker Compose [25], chỉ mở ở `127.0.0.1`.

### CI/CD

- **CI** trên GitHub Actions [26] kiểm định dạng, kiểu và chạy test trên Linux và Windows, kèm PostgreSQL thật. Lần chạy xanh gần nhất lúc viết: commit `4eaec73` (25/12/2026, run 51740451075). Workflow đóng gói `.exe` cũng đã chạy đạt (commit `529e860`, run 51427664725).
- **Triển khai** dùng `scripts/deploy.ps1`. Script kiểm mã hash của image và mô hình, chạy suy luận thử, và tự quay về bản trước khi lỗi.
- **CD tự động** đã có workflow, nhưng runner **chưa bật**. Hiện triển khai bằng tay.

Kết quả chạy thử ngày 24/12/2026 với mô hình tổng hợp, không phải bản phát hành thật:

| Tình huống | Kết quả |
|---|---|
| Triển khai v0.0.1 rồi v0.0.2 | Thành công |
| Bản v0.0.3 khởi động lỗi | Tự về v0.0.2 |
| Image dựng từ mã nguồn khác manifest | Từ chối, dịch vụ không đổi |
| Image không tồn tại | Từ chối |
| Sửa manifest của bản đã phát hành | Từ chối |
| Lui từ v0.0.2 về v0.0.1 | Thành công, 34 giây |

Nguồn: `D:/signora-derived/sn013/run4/state/deploy.log`. Ngày 25/12/2026, nhóm triển khai mô hình ứng dụng thật (`v0.1.0`, commit `4eaec73`, bundle `app-demo-tcn-seed0-aa681b20-4eaec73`) lên máy cá nhân của trưởng nhóm bằng cùng script: xong trong 25 giây, suy luận thử qua REST và WebSocket đều đạt, API dùng khoảng 0,7 GB RAM. Đây là manifest nội bộ, chưa phải bản phát hành trên GitHub.

### Bản `.exe`

Bản đóng gói bằng PyInstaller [27] đã tự kiểm đạt trên máy phát triển, trong thư mục có dấu tiếng Việt và không có Python trong PATH: trích điểm, mở cửa sổ, phát bốn định dạng clip và gọi API. Gói phát hành ghi mã commit, và chỉ được ghép với API dựng từ cùng commit.

Ngày 24/12/2026, bản này chạy cùng toàn bộ dịch vụ thật, với mô hình tổng hợp: tám mục tự kiểm đều đạt, và chạy liên tục 10 phút không có lỗi. Khi API dừng hoặc treo, ứng dụng báo lỗi và giữ các từ đã có. Nguồn: `docs/ops/kiem-toan-he-thong.md`.

Ngày 25/12/2026, bản `.exe` dựng từ `4eaec73` chạy với API và mô hình thật. Nhóm mở sáu clip validation, chọn trước khi chạy:

| Kết quả của app | Số clip |
|---|---|
| Nhận và đúng | 2 |
| Nhận nhưng sai ("mẹ" thành "bố") | 1 |
| "Chưa chắc", từ đúng đứng đầu gợi ý | 2 |
| "Chưa chắc", từ đúng không có trong gợi ý | 1 |

Tra cứu và phát clip cũng chạy đạt. Sáu clip chỉ để kiểm đường chạy, không phải số đo độ chính xác. Nguồn: `D:/signora-derived/real/exe.log`.

**NOT VERIFIED** trên máy Windows sạch và với người thật trước camera.

## 10. Phản hồi (Feedback)

- **Từ người dùng trong phiên:** người dùng xem ba ứng viên, sửa hoặc làm lại. Ứng dụng không lưu phiên để huấn luyện lại, vì chưa có cơ chế xin đồng ý.
- **Từ vận hành:** tỷ lệ "chưa chắc" hoặc lỗi tăng là dấu hiệu cần kiểm tra, chưa đủ để kết luận dữ liệu đã thay đổi.
- **Từ người biết ngôn ngữ ký hiệu:** **chưa có**. Đây là thiếu sót lớn nhất của dự án.
- **Quay lại các bước trước:** audit dữ liệu đã làm thay đổi yêu cầu (thêm mười từ, bỏ dịch câu) và cách chọn chỉ số (macro-F1).

---

## 11. Đạo đức AI

Đối chiếu mười nguyên tắc ở chương 3.

| Nguyên tắc | Đã làm | Còn thiếu |
|---|---|---|
| Minh bạch, giải thích được | Hiện ba ứng viên, nêu lý do từ chối, có thẻ dữ liệu và thẻ mô hình | Chưa giải thích mô hình dựa vào chuyển động nào |
| Công bằng | Chia theo người, dùng macro-F1 | Không có thông tin vùng miền, tuổi; test ít người |
| Bảo mật, phòng ngừa | Dịch vụ chỉ mở trên máy; mô hình không dùng pickle; kiểm hash | Chưa có kiểm thử bảo mật độc lập |
| Trách nhiệm | Mỗi lần chạy truy được về mã, dữ liệu, seed | Chưa có quy trình nhận khiếu nại |
| Quyền riêng tư | Không gửi hình, không lưu phiên | Xem mục 12 |
| Phúc lợi | Hướng tới hỗ trợ giao tiếp | Chưa kiểm chứng lợi ích với người Điếc |
| Tự do, tự chủ | Người dùng xác nhận mọi kết quả, luôn huỷ được | |
| Sự tin tưởng | Báo "chưa chắc" thay vì đoán; công bố giới hạn | Vẫn nhận nhầm 18,8% clip ngoài từ vựng; bỏ qua hơn nửa số clip trong từ vựng |
| Bền vững | Mạng nhỏ, chạy trên laptop | Chưa đo điện năng |
| Nhân phẩm | Không tuyên bố hiểu thay người Điếc | Chưa có người Điếc góp ý cách trình bày |

**Rủi ro khi dùng sai.** Nhận nhầm một từ có thể đổi nghĩa cả câu, chẳng hạn mất từ phủ định. Hệ thống không dùng cho tình huống y tế, pháp lý hoặc khẩn cấp.

## 12. Quyền riêng tư và quyền video

### Người dùng ứng dụng

- Hình từ camera được xử lý trên máy, không gửi đi và không ghi ra đĩa.
- Ứng dụng chỉ gửi toạ độ điểm mốc tới API trên cùng máy.
- Log không chứa toạ độ, từ nhận được hay văn bản tra cứu.

### Người trong video VieSign

Giấy phép trên Zenodo áp dụng cho bản ghi dữ liệu. README của bộ dữ liệu nêu rõ quyền phân phối lại từng video thuộc về chủ sở hữu. **Nhóm chưa xác minh quyền của từng clip.** Vì vậy nhóm:

- chỉ phát clip trong demo học tập, trên máy cục bộ, có ghi nguồn;
- không đưa video, toạ độ hay trọng số vào Git, image hoặc tệp `.exe`;
- không coi các giới hạn trên là bằng chứng đã có quyền.

### Ảnh minh hoạ do AI sinh

Nhóm đã viết quy trình sinh ảnh minh hoạ có người duyệt hai lần. **Chưa có ảnh nào được gửi đi hoặc sinh ra**, vì chưa có căn cứ cho phép chuyển khung hình có người thật tới dịch vụ bên ngoài. Khi chưa có ảnh được duyệt, ứng dụng dùng clip.

## 13. Khai báo sử dụng AI

Phần lớn mã nguồn do công cụ AI viết. Commit không ghi công cụ theo quy ước của nhóm, nên mục này là nơi khai báo chính thức.

| Công cụ | Việc đã làm |
|---|---|
| Claude Opus 5.5, 5.6 | Lên kế hoạch, điều phối; từ 24/12/2026 viết phần lớn mã trực tiếp; soạn bản nháp báo cáo này và danh mục tham khảo |
| Codex (`gpt-6.1-sol`) | Viết mã ở giai đoạn đầu (SN-003, SN-004) |
| Codex (`gpt-6.2-sol`) | Review kế hoạch và mã ở giai đoạn đầu |
| Công cụ AI (soạn dữ liệu thử) | 110 truy vấn đánh giá tra cứu |
| Antigravity (Gemini) | Dự kiến sinh ảnh minh hoạ, chưa gửi ảnh nào. Từng nằm trong quy trình viết mã trước 04/12/2026; hồ sơ hiện có không ghi lượt viết mã nào [CẦN ĐIỀN: nhóm xác nhận] |

Tên mô hình lấy từ cấu hình của nhóm. Các phần viết ngày 24/12/2026 được kiểm bằng test tự động, **chưa qua review độc lập như giai đoạn đầu**.

**Việc con người đã làm:** chọn đề tài và phạm vi, quyết định về dữ liệu và cách đánh giá, duyệt kế hoạch. [CẦN ĐIỀN: hai thành viên bổ sung và xác nhận].

Action Plan (mục 14.2) cam kết hai thành viên đọc, kiểm thử và giải thích được mã do AI tạo. Hiện **chưa có bằng chứng** cho cam kết này. Mỗi người điền phần mình thật sự đã đọc và giải thích được:

| Phần | Người đọc | Ngày | Đã tự chạy | Giải thích được |
|---|---|---|---|---|
| Dữ liệu, chia tập, chống rò rỉ | [CẦN ĐIỀN] | | | |
| Trích điểm, tiền xử lý | [CẦN ĐIỀN] | | | |
| Bốn mô hình, chọn ngưỡng | [CẦN ĐIỀN] | | | |
| Tách từ trong chuỗi | [CẦN ĐIỀN] | | | |
| API và tra cứu | [CẦN ĐIỀN] | | | |
| Ứng dụng desktop | [CẦN ĐIỀN] | | | |
| Triển khai, giám sát | [CẦN ĐIỀN] | | | |

Quy định của học phần về AI: **chưa xác nhận**, xem câu hỏi trong [yeu-cau-hoc-phan.md](yeu-cau-hoc-phan.md).

## 14. Phân công và đóng góp

| Thành viên | Phân công ban đầu | Đóng góp thực tế |
|---|---|---|
| Phạm Việt An | Dữ liệu, mô hình, đánh giá | [CẦN ĐIỀN] |
| Nguyễn Đăng Dương | Ứng dụng, API, triển khai | [CẦN ĐIỀN] |

Tới 25/12/2026, mọi commit trên `develop` do tài khoản của An tạo, gồm cả các phần thuộc phân công của Dương. Bảng đóng góp cần ghi đúng thực tế này.

## 15. Giới hạn

1. **Không có người biết ngôn ngữ ký hiệu kiểm chứng** nhãn, kết quả và cách trình bày.
2. **Độ chính xác còn thấp** với người chưa gặp, nhất là khi có 447 từ, và chênh nhiều giữa các người.
3. **Ít mẫu, ít người.** Chênh lệch nhỏ giữa hai phương pháp có thể do ngẫu nhiên.
4. **Mười từ bổ sung yếu hơn phần lõi.** "bạn", "muốn", "ai" không có clip test; "nhà" học từ một người; không từ nào có clip validation.
5. **Ngưỡng của ứng dụng dựa trên tập nhỏ**: 40 clip của 5 người, không có clip nào của mười từ bổ sung.
6. **Phần tách từ chỉ kiểm trên chuỗi tổng hợp.** Nhóm khoá kết quả khi chưa có video tự quay, nên chưa có phép kiểm độc lập.
7. **Từ vựng thiếu từ giao tiếp cơ bản** như "tôi", "không", "cảm ơn".
8. **Không dùng biểu cảm khuôn mặt**, dù đây là một phần của ngôn ngữ ký hiệu.
9. **Quyền từng clip chưa xác minh.**
10. **Webcam khác video huấn luyện.** Mức giảm chất lượng chưa đo.
11. **Độ phủ tay khác nhau giữa ba tập** (48,7% frame ở train, 78,5% ở test). Kết quả test có thể khác khi tay khó thấy hơn.
12. **Các từ có thể dính nhau khi tay giơ yên giữa hai từ.** Gặp khi chạy với hình vẽ, chưa kiểm với người thật. Người dùng nên hạ tay giữa hai từ.

## 16. Kết luận

1. **Chuyển động phân biệt được các từ tới mức nào?** Một phần. Phương pháp tốt nhất, TCN, đạt macro-F1 0,636 trên 94 từ và 0,337 trên 447 từ (bảng 1, 2). ST-GCN nhỏ gần ngang.
2. **Với người chưa gặp thì sao?** Các số trên đều đo với người chưa gặp. Kết quả chênh nhiều giữa từng người, nên cần thêm người trước khi kết luận chung.
3. **Có biết từ chối từ lạ không?** Chưa đủ tốt. Mô hình ứng dụng đúng 90,5% khi nó chịu trả lời, nhưng chỉ trả lời 46,7% clip trong từ vựng và vẫn nhận nhầm 18,8% clip ngoài từ vựng. Vì vậy người dùng phải xác nhận từng từ.
4. **Có phản hồi kịp không?** Có, trên máy thử. Từ lúc nghỉ tay đến lúc hiện từ mất 573 ms (p50) và 706 ms (p95), trong đó 500 ms là khoảng nghỉ cố ý chờ. Chưa đo với webcam và máy khác.

Việc chưa xong và hướng tiếp theo: [huong-phat-trien.md](huong-phat-trien.md).

## Tài liệu tham khảo

Danh mục đầy đủ và cách đối chiếu nguồn: [tham-khao.md](tham-khao.md).
