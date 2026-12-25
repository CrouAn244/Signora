# Thẻ dữ liệu (data card)

Cập nhật 24/12/2026. Số liệu lấy từ báo cáo audit [viesign-audit.md](viesign-audit.md), các tệp `manifests/*.json` và `manifests/viesign/inventory.csv`. Chỗ ghi **NOT VERIFIED** là chưa kiểm.

## 1. Nguồn

| Mục | Nội dung |
|---|---|
| Bộ dữ liệu | VieSign-10K, Zenodo record 23610105 |
| Nguồn video gốc | YouTube và QIPEDC, theo README của bộ dữ liệu |
| Quy mô trên máy nhóm | 10.553 tệp (6.344 MP4, 4.209 WebM), 6,25 GB. Nhiều hơn 38 tệp so với số 10.515 công bố, chưa giải thích được |
| Có nhãn | 7.664 clip, 1.182 nhãn. 2.889 tệp không có nhãn, không dùng |
| Tập đánh giá SI447 | 4.252 clip, 447 lớp, đã chia sẵn theo người |
| Thời lượng | 0,2–17,48 giây, trung vị 3,37 giây |

Nhóm không thu thập dữ liệu huấn luyện mới. Video tự quay chỉ dùng để đo ranh giới khoảng nghỉ (`pause-recording.md`), không dùng để dạy hay chấm nhãn từ.

Nguồn đã xem nhưng không dùng: VSL400 (đã xin quyền ngày 25/11/2026, chưa được duyệt), Multi-VSL (bản đầy đủ và điều khoản chưa công khai).

## 2. Cách chia

Ba bộ từ vựng, mỗi bộ có manifest riêng. Ô trong bảng là số clip / số lớp / số người.

| Vai trò | evaluation-447 | evaluation-subset | app-demo |
|---|---|---|---|
| train | 2.344 / 447 / 25 | 859 / 94 / 20 | 847 / 104 / 18 |
| val | 1.020 / 447 / 13 | 318 / 94 / 9 | 88 / 39 / 11 |
| test | 887 / 447 / 12 | 253 / 94 / 6 | 270 / 101 / 6 |
| unknown_val | 896 / 473 / 11 | 896 / 473 / 11 | 80 / 35 / 7 |
| unknown_test | 439 / 205 / 9 | 439 / 205 / 9 | 426 / 199 / 9 |

- `evaluation-447` giữ cách chia VieSign công bố, chỉ bỏ một clip validation (`VTV2172`) mà An kết luận là cùng lần quay với một clip test. Không người nào có mặt ở hai tập (giao bằng 0 cho cả ba cặp).
- `evaluation-subset` gồm 94 lớp có ít nhất 6 clip train, 2 clip val, 2 clip test. Quy tắc dựa trên số đếm, chốt trước khi huấn luyện, không dựa vào điểm test.
- `app-demo` gồm 94 lớp trên cộng 10 từ bổ sung cho ứng dụng. Kết quả của bộ này không so với hai bảng evaluation.
- `unknown_*` là clip của những từ nằm ngoài từ vựng, dùng để đo khả năng từ chối.

Quy tắc đầy đủ, seed và hash: [manifests.md](manifests.md).

## 3. Đặc điểm cần biết khi đọc kết quả

Đếm trên các manifest ở trên.

| Chỉ số | 447: train | 447: test | 94 lớp: train | 94 lớp: test |
|---|---|---|---|---|
| Clip mỗi lớp (nhỏ nhất / trung vị / lớn nhất) | 1 / 4 / 22 | 1 / 2 / 8 | 6 / 8 / 19 | 2 / 2 / 6 |
| Số lớp có không quá 2 clip | 130 | 337 | 0 | 51 |
| Số lớp chỉ có một người thực hiện | 127 | 409 | 0 | 81 |
| Tỷ lệ clip thuộc ba người nhiều nhất | 39,6% | 67,4% | 47,4% | 79,4% |

- Mỗi lớp có rất ít mẫu. Kết quả theo từng lớp dao động mạnh: một lớp có 2 clip test chỉ nhận được độ nhớ 0%, 50% hoặc 100%.
- Test của tập con chỉ có 6 người, ba người chiếm gần 80% số clip. "Độc lập người" ở đây nghĩa là độc lập theo mã người trong metadata, chưa phải kiểm trên nhiều người.
- Nhiều lớp là danh từ (đồ vật, con vật, món ăn). SI447 thiếu các từ giao tiếp như "tôi", "bạn", "không", "muốn", "ăn", "cảm ơn". Bộ từ này không đủ để hội thoại.
- Video gốc quay trong điều kiện ổn định, khác webcam của người dùng.

### Mười từ bổ sung của app-demo

| Từ | Clip học / người | Clip test / người | Ghi chú |
|---|---|---|---|
| bệnh viện | 10 / 4 | 3 / 1 | |
| uống | 5 / 3 | 1 / 1 | |
| khỏe | 5 / 2 | 3 / 1 | |
| nhà | 5 / 1 | 4 / 2 | học từ **một người duy nhất** |
| học | 3 / 2 | 3 / 1 | |
| đau | 3 / 3 | 2 / 1 | |
| chào | 2 / 2 | 1 / 1 | |
| muốn | 3 / 2 | 0 | **không có clip test** |
| ai | 3 / 2 | 0 | **không có clip test** |
| bạn | 2 / 2 | 0 | **không có clip test** |

Không từ nào trong nhóm này có clip validation. Ứng dụng gắn nhãn "ít dữ liệu" cho cả mười từ. Ba từ không có test không được gán điểm, kể cả điểm 0.

## 4. Chất lượng đã kiểm

- Đọc được 10.553/10.553 tệp. 4.299 clip có số frame đọc được ít hơn metadata 1–2 frame, được coi là sai số ước lượng của container.
- 364 cặp tệp trùng từng byte. Không cặp nào nối clip của người trong tập test với người khác. Trong cùng một tập có 35 cặp ở train, 20 ở val và 5 ở test; benchmark giữ nguyên các cặp này.
- Ba cặp trùng byte nhưng khác nhãn. Cặp `B0912`/`B0913` nằm trong SI447-val.
- An đã xem tay 32 cặp hình nghi cùng nguồn, 2 tệp test và 28 clip đại diện ngày 25/12/2026. Một cặp cùng nguồn, clip validation của cặp đó đã bị bỏ. Hướng ảnh và độ khớp nhãn chỉ mới kiểm trên 30 clip này. Chi tiết: [viesign-audit.md](viesign-audit.md) mục 6 và 8.

Nhãn lấy nguyên từ nguồn. Nhóm không có người biết ngôn ngữ ký hiệu để xác nhận nhãn đúng.

## 5. Dữ liệu dẫn xuất

Mỗi clip được trích thành toạ độ điểm mốc bằng MediaPipe HolisticLandmarker 1.2.3 (sha256 của model: `e2dab611…c3f8`). Cache giữ thân, hai tay, mặt. Mô hình chỉ dùng 67 điểm: 25 điểm thân và 21 điểm mỗi tay.

Đo trên 56 clip train/val ngày 24/12/2026 (7.052 frame, 34 MP4 và 22 WebM, clip dài nhất 16,28 giây, 4 tiến trình, `scripts/extract_batch.py benchmark`):

| Chỉ số | Giá trị |
|---|---|
| Clip trích được | 56/56 |
| Frame thấy thân / ít nhất một tay / hai tay | 99,8% / 67,4% / 32,6% |
| Điểm thân bị che, không dùng | 9,0% |
| Tốc độ | 97,9 frame/giây; mỗi frame trung vị 31,9 ms, p95 61,1 ms |
| Dung lượng cache | 44,5 MB cho 56 clip, khoảng 0,8 MB mỗi clip |

Cùng 56 clip, đổi số tiến trình (`benchmark` trên máy 32 GB, ba lượt nối nhau cùng ngày):

| Tiến trình | Frame/giây | ms/frame trung vị / p95 | RAM dùng thêm lúc cao nhất | Dự báo trích cả ba tập |
|---|---|---|---|---|
| 4 | 97,9 | 31,9 / 61,1 | 4,4 GB | 119 phút |
| 6 | 119,4 | 36,7 / 78,3 | 6,1 GB | 97 phút |
| 8 | 124,7 | 41,5 / 112,4 | 7,7 GB | 93 phút |

Từ 6 lên 8 tiến trình chỉ nhanh thêm 4% nhưng tốn thêm 1,6 GB. RAM là mức giảm của RAM trống cả máy nên gồm cả việc khác đang chạy lúc đó. Dự báo tính theo 697.578 frame của 7.604 clip có nhãn đã gán train/val/test, giả định máy không bận việc khác.

Đã trích toàn bộ 7.604/7.604 clip có nhãn thuộc train, val, test (697.578 frame, 6,95 giờ, 4,5 GB), không clip nào lỗi, `verify` đạt. Trên SI447, tỉ lệ frame thấy ít nhất một tay là 48,7% ở train, 56,4% ở val và 78,5% ở test: các nhóm video khác nhau rõ về độ phủ tay. Bảng theo từng tập, quyền thư mục và bản sao DVC: [keypoint-cache.md](keypoint-cache.md).

## 6. Quyền sử dụng

- Giấy phép trên Zenodo áp dụng cho bản ghi dữ liệu. README của bộ dữ liệu nói rõ quyền phân phối lại từng video phụ thuộc chủ sở hữu. **Quyền của từng clip chưa được xác minh**, metadata cũng không có URL nguồn theo clip.
- Nhóm giới hạn việc phát video trong demo học tập trên máy cục bộ, có ghi công. Giới hạn này là lựa chọn phạm vi, không phải bằng chứng đã có quyền.
- Video, frame, toạ độ điểm mốc và trọng số không nằm trong Git, image Docker, tệp `.exe` hay bản phát hành.
- Toạ độ điểm mốc vẫn là dữ liệu dẫn xuất từ người thật, nên được lưu ngoài Git và không chia sẻ.
- Gửi khung hình cho dịch vụ sinh ảnh cần căn cứ riêng. Hiện chưa có căn cứ và chưa gửi ảnh nào (`docs/illustrations/README.md`).

## 7. Không nên dùng cho

- Đánh giá năng lực ngôn ngữ ký hiệu của một người.
- Kết luận về chất lượng dịch câu hoặc hội thoại.
- Nhận dạng danh tính người trong video.
- Bất kỳ mục đích thương mại hoặc phân phối công khai nào khi quyền từng clip chưa rõ.
