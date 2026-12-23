# Kiến trúc hệ thống

Cập nhật 24/12/2026, theo mã trên `develop` và các nhánh `feat/sn-011-ml`, `feat/sn-013-api`, `feat/sn-014-desktop`, `feat/sn-021-retrieval`. Phần `infra/`, CI mở rộng, CD và đóng gói `.exe` mô tả theo bản đang hoàn thiện, chưa commit lúc viết. Trạng thái từng phần: [report/huong-phat-trien.md](report/huong-phat-trien.md).

## 1. Toàn cảnh

Ứng dụng và các dịch vụ chạy trên cùng một laptop Windows. Mọi cổng chỉ mở ở `127.0.0.1`. Ứng dụng trích điểm mốc ngay trên máy và chỉ gửi toạ độ, không gửi hình.

```mermaid
flowchart LR
  subgraph host["Windows"]
    CAM["Camera hoặc tệp video"] --> KP["signora.keypoints<br/>MediaPipe Holistic"]
    KP --> UI["App PySide6<br/>Một từ, Chuỗi ký hiệu, Tra cứu"]
  end
  subgraph docker["Docker Compose, chỉ mở 127.0.0.1"]
    API["FastAPI :8000"]
    PG[("PostgreSQL + pgvector :5433")]
    ML["MLflow :5001"]
    PR["Prometheus :9090"]
    GR["Grafana :3001"]
  end
  BUNDLE["Gói suy luận<br/>thư mục chỉ đọc"]
  MEDIA["Clip VieSign<br/>thư mục chỉ đọc"]
  UI -->|"REST: một đoạn điểm mốc"| API
  UI <-->|"WebSocket: chuỗi có khoảng nghỉ"| API
  UI -->|"REST: văn bản tra cứu"| API
  BUNDLE --> API
  MEDIA --> API
  API --> PG
  ML --> PG
  PR -->|"đọc /metrics"| API
  GR --> PR
```

Huấn luyện chạy trực tiếp trên Windows để dùng GPU, ngoài Docker, và ghi kết quả vào MLflow.

## 2. Thư mục mã

| Thư mục | Vai trò |
|---|---|
| `src/signora/contracts` | Hợp đồng dữ liệu dùng chung: chuỗi điểm mốc, kết quả, thông điệp WebSocket, tra cứu, gói suy luận |
| `src/signora/keypoints` | Trích điểm mốc, dùng chung cho huấn luyện và ứng dụng |
| `src/signora/features` | Chuẩn hoá và đặc trưng, dùng chung cho huấn luyện và API |
| `src/signora/segmentation` | Tách chuỗi theo khoảng nghỉ |
| `src/signora/bundle` | Ghi, kiểm và nạp gói suy luận |
| `src/signora/retrieval` | Tra cứu văn bản, danh mục, ảnh minh hoạ |
| `ml/` | Audit dữ liệu, manifest, huấn luyện, chấm điểm, quy trình ảnh minh hoạ |
| `services/api` | API FastAPI |
| `apps/desktop` | Ứng dụng Windows |
| `infra/` | Compose, Dockerfile, migration, Prometheus, Grafana |

Dùng chung một đường tiền xử lý cho huấn luyện và suy luận để mô hình không nhận dữ liệu khác với lúc học.

## 3. Ký hiệu → chữ

### Một từ

```mermaid
sequenceDiagram
  actor U as Người dùng
  participant A as App
  participant S as API
  participant M as Gói suy luận
  U->>A: Bắt đầu, ra dấu, Kết thúc
  A->>A: Trích 67 điểm mỗi frame (frame chưa lật)
  A->>S: POST /v1/recognize
  S->>S: Kiểm hợp đồng, phiên bản, kích thước
  S->>M: Chuẩn hoá theo vai, lấy mẫu lại, suy luận
  M-->>S: Trạng thái và top 3
  S-->>A: accepted, uncertain hoặc invalid_input
  U->>A: Xác nhận, chọn lại hoặc làm lại
```

### Chuỗi có khoảng nghỉ

```mermaid
sequenceDiagram
  participant A as App
  participant S as API
  participant G as PauseSegmenter
  A->>S: hello (phiên bản app, schema, bộ trích điểm)
  S-->>A: hello_ack hoặc incompatible
  A->>S: start
  loop trong lúc ra dấu
    A->>S: frames (tối đa 60 frame mỗi thông điệp)
    S->>G: đẩy frame
    G-->>S: đoạn, khi tay đã nghỉ đủ lâu
    S-->>A: segment (một thẻ từ)
  end
  A->>S: end
  S-->>A: segment cuối nếu có, rồi closed
```

- Bộ phân đoạn có bốn trạng thái: chờ, hoạt động, nghỉ ứng viên, kết thúc. Tốc độ tay tính theo bề rộng vai mỗi giây. Ngưỡng hiện là **heuristic, chưa hiệu chuẩn**.
- App khử trùng theo cặp `(session_id, segment_id)`. Mất kết nối thì mở phiên mới, không ghép đoạn dở.
- Hàng đợi của API có giới hạn. Đầy thì API ngừng đọc để client chậm lại, quá hạn mới báo `buffer_overflow`.
- Câu được ghép bằng quy tắc: khoảng trắng, viết hoa, dấu câu. App không thêm, bỏ hay đổi thứ tự từ, và người dùng phải xác nhận.

## 4. Chữ → ký hiệu

```mermaid
flowchart LR
  T["Văn bản"] --> N["Chuẩn hoá Unicode, giữ dấu và vị trí gốc"]
  N --> D{"Khớp dài nhất<br/>trên 1.182 nhãn"}
  D -->|"khớp"| M["Thẻ ký hiệu"]
  D -->|"còn lại"| X["Phần chưa hỗ trợ<br/>kèm lý do"]
  X --> B["Gợi ý BM25"]
  X --> E["Gợi ý ngữ nghĩa<br/>e5-small + pgvector"]
  B --> C["Người dùng xác nhận"]
  E --> C
  C --> M
  M --> V["Clip từ thư mục chỉ đọc<br/>hoặc ảnh minh hoạ đã duyệt"]
```

Đây là tra cứu từng từ, không phải dịch câu. Phần chưa hỗ trợ luôn được tô rõ. Gợi ý gần nghĩa không tự thay từ của người dùng.

## 5. Dữ liệu và mô hình

```mermaid
flowchart TD
  RAW["data/ VieSign, chỉ đọc, ngoài Git"] --> AUD["Audit: decode, hash, trùng lặp"]
  AUD --> GATE{"Cổng SN-003<br/>An xem tay và ký"}
  AUD --> MAN["Manifest: evaluation-447,<br/>evaluation-subset, app-demo"]
  RAW --> EXT["Trích điểm mốc"] --> CACHE["Cache ngoài Git"]
  MAN --> GUARD["Chốt chặn rò rỉ người test"]
  CACHE --> GUARD
  GATE --> TRAIN["Huấn luyện SVM, GRU, TCN, ST-GCN"]
  GUARD --> TRAIN
  TRAIN --> VAL["Chọn cấu hình và ngưỡng trên validation"]
  VAL --> FREEZE["Khoá danh sách run"]
  FREEZE --> TEST["Chấm test"]
  VAL --> BUN["Gói app_demo"] --> REL["Release manifest"]
```

Việc chấm test chỉ chạy được sau khi khoá. Mỗi lần chấm ghi một dòng vào `test-access.jsonl`.

## 6. Kiểm tương thích phiên bản

| Thành phần | Kiểm ở đâu | Khi lệch |
|---|---|---|
| Phiên bản app, schema điểm mốc, bộ trích điểm | `GET /v1/version` khi mở app; `hello` của WebSocket | App khoá nhận diện và nêu lý do |
| Bộ trích điểm trong yêu cầu REST | `POST /v1/recognize` | Lỗi `incompatible` |
| Digest, vai trò, bộ trích điểm của gói | Lúc API khởi động | `/readyz` trả 503 |
| SHA-256 của tệp trong gói | Lúc nạp gói | Từ chối nạp |
| Migration và danh mục tra cứu | `/readyz` | 503 kèm tên phần thiếu |

Một gói được giữ nguyên suốt đời tiến trình API, không đổi giữa phiên.

## 7. Phát hành và lui bản

```mermaid
flowchart LR
  DEV["Nhánh task"] --> CI["CI GitHub: lint, kiểu, test,<br/>PostgreSQL, build image"]
  CI --> MANI["releases/vX.json<br/>ghim SHA, image, gói, client"]
  MANI --> DEP["scripts/deploy.ps1"]
  DEP -->|"kiểm digest sai"| REJ["Từ chối, dịch vụ không đổi"]
  DEP --> RUN["Migration, khởi động, chạy thử suy luận"]
  RUN -->|"đạt"| OK["Bản mới"]
  RUN -->|"lỗi"| BACK["Tự về bản trước"]
```

Workflow `cd.yml` có thể gọi cùng script khi đẩy tag `v*`, nhưng **runner chưa được đăng ký**, nên hiện việc triển khai chạy bằng tay. Lý do và điều kiện bật: `docs/ops/cd-rollback.md`.

## 8. Quyền riêng tư và an toàn

- WebSocket và REST chỉ mang toạ độ. App không ghi hình, toạ độ hay câu của người dùng ra đĩa.
- Log của API là JSON, không có toạ độ, nhãn, văn bản tra cứu hay câu lỗi của ngoại lệ. Nhãn của Prometheus chỉ nhận giá trị cố định.
- API chỉ nhận host loopback. Container chạy với hệ tệp chỉ đọc và người dùng không có quyền quản trị.
- Clip và gói suy luận gắn vào container ở chế độ chỉ đọc, không nằm trong image.

## 9. Lựa chọn chính và đánh đổi

| Lựa chọn | Lý do | Đánh đổi |
|---|---|---|
| Trích điểm trên máy người dùng | Không gửi hình, dùng chung mã với huấn luyện | App nặng hơn vì mang theo MediaPipe |
| Dùng điểm mốc thay cho ảnh | Ít dữ liệu, mô hình nhỏ, ít phụ thuộc nền | Mất chi tiết ảnh; lỗi của MediaPipe truyền sang mô hình |
| Tách `evaluation` và `app_demo` | Mở rộng từ vựng mà không làm hỏng bảng so sánh | Phải quản lý hai bộ manifest và ngưỡng |
| Người dùng chủ động nghỉ giữa các từ | Tách từ được khi không có dữ liệu câu | Không phải ký hiệu liên tục tự nhiên |
| Chạy cục bộ | Không cần máy chủ thuê, giữ dữ liệu trên máy | Máy dùng thử phải có Docker và backend |
| PyInstaller dạng thư mục | Kèm được model và thư viện nhị phân | Phải phát hành cả thư mục |
