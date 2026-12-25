# Đo độ trễ nhận diện

Script: `scripts/measure_latency.py` (SN-028). Nó mở cửa sổ app thật, đưa hình vào đúng chỗ của camera rồi chạy hai đường, mỗi lúc một lượt:

- **WS**, tab Chuỗi ký hiệu: từ đầu lần nghỉ tay tới lúc thẻ vẽ xong.
- **REST**, tab Một từ: từ lúc bấm Kết thúc tới lúc kết quả vẽ xong. Đường này không có bước chờ nghỉ.

API, segmenter, MediaPipe, WebSocket và giao diện đều là mã đang dùng. Script chỉ ghi mốc thời gian ở các điểm nối, không sửa app hay API.

**Trạng thái (25/12/2026):** đã đo chính thức với mô hình app thật, tệp `20261225T102333Z-official-video`; số ở [báo cáo](../report/bao-cao.md) mục 8.4. Nguồn là video ghép từ clip huấn luyện, chưa phải webcam. Số trên bản phát hành cuối: **NOT VERIFIED**, cần đo lại khi có SHA phát hành.

## Các khâu

| Khâu | Từ | Tới |
|---|---|---|
| wait | app nhận frame cuối của đoạn (`t_end_ms`) | app nhận frame làm đoạn được chốt |
| extract_queue | app nhận frame chốt | MediaPipe bắt đầu frame đó |
| extract | MediaPipe bắt đầu | MediaPipe xong |
| client (WS) | trích xong | chunk có frame chốt bắt đầu gửi; app gom chunk mỗi 50 ms |
| client (REST) | bấm Kết thúc | yêu cầu bắt đầu gửi |
| network | bắt đầu gửi | app nhận kết quả, trừ `timing.total_ms` của server |
| server_other | `total_ms` trừ normalize và infer: hàng đợi, giải mã frame, phân đoạn | |
| normalize, infer | `timing` server trả về | |
| ui | app nhận kết quả | Qt vẽ xong thẻ |

Ở mỗi lượt các khâu cộng lại đúng bằng `total`. p50 hay p95 của từng khâu thì không cộng được với nhau. `after_boundary` là `total` trừ `wait`, tức phần máy tính toán sau khi đã chắc là nghỉ.

Decode và extract còn được đo trên mọi frame. Decode xảy ra trước lúc app nhận frame nên không nằm trong tổng.

Segmenter đo tốc độ tay trên cửa sổ 100 ms nên thấy "yên" muộn hơn lúc tay dừng. Với hình tổng hợp, script biết lúc dừng thật và ghi độ lệch ở `rest_detect`, ngoài tổng. Với người thật thì chưa đo được, cần mốc gán tay.

## Chưa đo được

- Phơi sáng, driver camera, USB; tốc độ quét của màn hình.
- Decode của camera: `read()` gồm cả thời gian chờ frame kế.
- Đỉnh RAM rất ngắn của API trong Docker: `docker stats` chỉ cập nhật khoảng mỗi giây. API ngoài không chạy trong Docker của máy đo thì không có số RAM.

Tệp kết quả luôn có mục này, theo đúng nguồn hình đã dùng.

## Chạy thử

Cần môi trường có đủ app và API, và model MediaPipe (`SIGNORA_MODEL`). Chạy từ gốc repo, qua script giữ khoá việc nặng của máy:

```sh
python -m ml.train.synthetic_bundle --out D:/signora-derived/latency/bundle-synthetic   # một lần
bash plan/tools/heavy.sh 4 python -m scripts.measure_latency --bundle D:/signora-derived/latency/bundle-synthetic
```

Mặc định 100 lượt hợp lệ mỗi đường sau 5 lượt làm nóng, mất khoảng 6 phút. `QT_QPA_PLATFORM=offscreen` để không hiện cửa sổ; khi đó số UI không gồm việc vẽ ra màn hình thật.

Lượt chạy thử có ba giới hạn, và tệp kết quả ghi rõ từng cái:

- Máy có thể đang làm việc khác.
- Bundle tổng hợp: normalize và infer không phải của mô hình phát hành.
- Hình que không có người: MediaPipe thường không tìm thấy người nên bỏ qua phần tay và mặt, nhanh hơn thật. Thời gian trích là thật, còn keypoint đưa tiếp vào app là chuỗi tổng hợp.

## Đo chính thức

1. Tắt mọi việc khác trên máy, cắm sạc. Mã đã commit, đúng SHA của bản phát hành.
2. Mở Compose bằng bundle phát hành (`docs/ops/chay-local.md`) để đo khi app và Compose chạy cùng nhau.
3. Chuẩn bị nguồn hình: một video tự quay có đồng ý, nhiều ký hiệu, sau mỗi ký hiệu nghỉ khoảng một giây (`docs/data/pause-recording.md`). Script phát lặp tệp này như camera. Không dùng clip của người thuộc SI447-test. Muốn đo với camera thật thì thay `--video` bằng `--camera 0`, đứng ra dấu và nghỉ đều cho tới khi đủ lượt; ở phần Một từ, app tự ghi mỗi lượt 1,2 giây nên cứ vẫy tay liên tục.
4. Chạy. Cửa sổ có tiêu đề "ĐANG ĐO ĐỘ TRỄ" phải mở suốt lượt đo, khoảng 15 phút; che đi được, thu nhỏ thì không.

```sh
bash plan/tools/heavy.sh 4 python -m scripts.measure_latency --official \
  --bundle <thư mục bundle phát hành> --video <video tự quay> \
  --api-url http://127.0.0.1:8000 --api-ref <digest image API>
```

`--official` từ chối chạy khi bundle hoặc nguồn hình là tổng hợp, mã chưa commit, dưới 100 lượt, hoặc thiếu `--api-ref`. API đang chạy bundle khác với `--bundle` cũng bị từ chối. Với `--api-url` trỏ vào máy này, script tự tìm container đang mở cổng đó và theo dõi `docker stats` suốt lượt đo; bỏ `--api-url` thì script tự mở API ở tiến trình riêng và đo RAM của tiến trình đó.

Mã thoát: 0 đủ lượt, 1 thiếu lượt (bảng ghi **CHƯA ĐỦ**), 2 sai tham số.

## Kết quả

Ở `D:/signora-derived/latency/`, ngoài Git: `<giờ>-<trial|official>-<nguồn>.json` và bảng `.md` cùng tên. Trong đó có p50, p95, lớn nhất và mẫu số từng khâu; số lượt hợp lệ và lỗi; máy, SHA mã, digest và vai trò bundle; RAM đỉnh của app, API và RAM trống thấp nhất của máy. RAM của API ghi kèm nguồn ở `memory.api_source`: `process` là working set đỉnh của tiến trình, `docker_stats` là số lớn nhất trong `api_samples` lần đọc. Hai cách tính khác nhau, đừng so trực tiếp. Không có keypoint, tên clip, nhãn hay văn bản.

Lượt bị tính là lỗi, không vào p50/p95: `invalid_input`, `no_paint` (thẻ không được vẽ, thường do cửa sổ đo bị thu nhỏ; `window_hidden` đếm số kết quả WS tới lúc cửa sổ đang ẩn), `missed_signs` (chỉ nguồn tổng hợp: tay đã dừng mà không ra đoạn), và mã lỗi API hoặc mất kết nối.

`infer` chạy trên CPU với mọi loại mô hình, đúng như API phát hành.
