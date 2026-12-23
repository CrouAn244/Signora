# App desktop Signora (luồng B)

App Windows bằng PySide6: tab Một từ, Chuỗi ký hiệu, Tra cứu. Cách chạy, đóng gói và ảnh màn hình ở `docs/desktop/README.md`.

| Tệp | Việc |
|---|---|
| `config`, `net`, `stream`, `cards`, `sentence`, `highlight`, `geometry`, `capture` | Lõi không cần Qt, test được trên CI Linux |
| `backend` | Protocol của bộ trích keypoint, bản thật nối tới `signora.keypoints` |
| `camera`, `files` | QThread đọc camera, trích keypoint, đọc tệp video |
| `context`, `capture_panel`, `word_tab`, `sequence_tab`, `lookup_tab`, `entry_view`, `player` | Giao diện |
| `smoke`, `packaging/` | Tự kiểm và đóng gói PyInstaller |

Quy ước cần giữ:

- Keypoint luôn tính trên frame **chưa lật**. Lật gương chỉ nằm trong `PreviewWidget`.
- Frame bị bỏ vì quá tải để lại khoảng trống `seq`; `t_ms` là lúc camera trả frame, không nội suy.
- Kết quả đến sau khi huỷ bị bỏ ở ba nơi: `NetTask.cancel`, `StreamSession.cancel`, `CardDeck.close_session`.
- Offset của API tính theo ký tự Unicode. Đưa vào Qt phải qua `utf16_offset`.
- Không ghi hình, keypoint hay câu của người dùng ra đĩa. Clip tra cứu phát từ bộ nhớ.
