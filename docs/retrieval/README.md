# Tra cứu chữ → ký hiệu (SN-021, SN-035, SN-033)

Kết quả đo: [danh-gia-tra-cuu.md](danh-gia-tra-cuu.md).

## Một lượt tra cứu

1. `signora.retrieval.text` chuẩn hoá NFC, chữ thường, một kiểu đặt dấu (hoà → hòa) và giữ offset
   code point của văn bản gốc, kể cả đầu vào NFD. Dấu thanh không bị bỏ.
2. Khớp dài nhất theo token trên 1.182 nhãn. Không khớp giữa từ, không vắt qua dấu câu, không cắt
   đôi cụm số (`8/3`, `5%`, `1.000`). Khớp cả câu là `exact`, khớp một đoạn là `longest`.
3. Mọi phần còn lại vào `unsupported_parts` kèm lý do: phủ định, số, thời gian, tên riêng, ký hiệu
   hoặc từ chưa có.
4. Phần còn lại được gợi ý bằng BM25 rồi embedding. Gợi ý luôn có `needs_confirmation = true`, đoạn
   đó vẫn nằm trong `unsupported_parts`. Gõ thiếu dấu (`tu tin`) và khác y/i (`mỹ`/`mĩ`) cũng chỉ
   là gợi ý, mang `match_type = "bm25"`. Gợi ý làm mất hoặc thêm phủ định bị loại.

`score` của BM25 là điểm đã chia theo điểm tối đa của truy vấn, của `semantic` là cosine. Hai loại
không so được với nhau và không phải xác suất.

Giới hạn đã biết: không có bộ tách từ, nên một tiếng của từ ghép lạ có thể khớp nhãn đơn (`nhà`
trong `nhà thương`). Cụm không quá 4 tiếng gặp trường hợp này được gợi ý thêm theo cả cụm.

## Danh mục

- Mỗi clip có nhãn là một entry, `entry_id` = `video_id`. Tổng 7.664 entry, 1.182 nhãn.
- `catalog_version` là hash nội dung danh mục, gồm cả ghi công và trạng thái quyền.
- Hậu tố B/N/T trong ID giữ ở cột `variant_code`. Nguồn không giải thích hậu tố, nên `region` luôn
  để trống.
- Mỗi nhãn trả tối đa 6 clip khác nội dung: có minh hoạ, rồi phát được, rồi luân phiên hậu tố, rồi
  theo ID.

## Cài đặt

```
python -m services.api.migrate up
python -m ml.retrieval_eval.fetch_model D:/signora-derived/models   # một lần, cần mạng
python scripts/seed_catalog.py --model-dir D:/signora-derived/models
```

`seed_catalog.py` cần `SIGNORA_DATABASE_URL` có quyền ghi. Chạy lại không thêm dòng. Seed một
inventory cũ là lui danh mục; API dùng danh mục mới sau khi khởi động lại.

Ghép vào API:

```python
backend = LazyBackend(LookupConfig(database_url, media_dir, model_dir, illustration_dir))
create_app(
    settings,
    recognizer,
    routers=[create_lookup_router(backend)],
    checks={"lookup": backend.problem},
)
```

`GET /v1/lookup/status` cho biết phần ngữ nghĩa và minh hoạ có đang chạy không, vì sao. Thiếu model
hoặc vector thì khớp từ điển và BM25 vẫn chạy, `/readyz` vẫn đạt.

`media_dir` là thư mục chứa trực tiếp các tệp video (`data/VieSign10K/VieSign10K/video_raw`), mount
chỉ đọc. Thư mục được quét một lần lúc nạp; tệp thiếu hoặc sai kích thước thì `video_url = null`.

## Ảnh minh hoạ

Hồ sơ duyệt nằm trong các bảng `illustration_*`, thao tác qua `signora.retrieval.review_store`:

| Hàm | Việc |
|---|---|
| `add_set`, `add_image` | Nhận bộ và ảnh từ staging; sinh lại là attempt mới, chờ duyệt |
| `review_image` | Đạt / sai / sinh lại từng ảnh, có nhật ký |
| `approve_set` | Duyệt nguyên bộ khi mọi bước đạt; sửa ảnh hay mô tả sau đó thì mất phê duyệt |
| `publish_snapshot` | Xuất các bộ đã duyệt thành thư mục bất biến |
| `revoke_set` | Thu hồi vĩnh viễn một `set_version` |

`snapshot.pin_snapshot(root, version)` đưa snapshot vào dùng hoặc lui về bản cũ, có hiệu lực không
cần khởi động lại. API không đọc bảng duyệt mà chỉ đọc snapshot đang ghim. Bộ thiếu ảnh, sai hash,
khác clip nguồn hoặc đã thu hồi thì không xuất hiện, URL trực tiếp trả 404.
