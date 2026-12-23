# Đánh giá tra cứu (SN-021, SN-040)

Đo ngày 24/12/2026 trên máy An (Windows, CPU, 4 luồng), `catalog_version = viesign-f6fb840396bd55e8`.

**Tập truy vấn do AI soạn, nhãn kỳ vọng chưa được An duyệt.** Tập nhỏ (34 truy vấn khái niệm mỗi
phần), nên chênh vài truy vấn chưa nói lên khác biệt chắc chắn.

## Tập truy vấn

`ml/retrieval_eval/queries.jsonl`, 110 truy vấn: dev 55, test 55, SHA-256 (xuống dòng LF)
`c618835b…10b7`. Việc chia được commit trước khi chỉnh ngưỡng.

| Nhóm | dev / test | Ví dụ |
|---|---|---|
| Khớp đúng, kiểu đặt dấu | 5 / 5 | `tàu hoả`, `Tòa án` |
| NFD | 3 / 3 | `mệt mỏi` ở dạng tách dấu |
| Gõ không dấu | 6 / 6 | `benh vien` |
| Thiếu một phần nhãn, y/i | 8 / 8 | `sầu riêng`, `mỹ thuật` |
| Đồng nghĩa | 10 / 10 | `phi cơ` → máy bay |
| Đồng âm, nhiều biến thể | 2 / 2 | `đường` |
| Phủ định | 5 / 5 | `tôi không đi học` |
| Số, thời gian | 5 / 5 | `ngày 8/3` |
| Tên riêng | 2 / 2 | `đi Sa Pa` |
| Ngoài miền | 9 / 9 | `lạm phát` |

## Ngưỡng

Quét trên dev, mục tiêu là trung bình của recall@5 khái niệm và tỷ lệ từ chối ngoài miền. Lấy điểm
giữa vùng tốt nhất của e5-small: BM25 0,60 (vùng 0,55–0,65), cosine 0,88 (vùng 0,875–0,885).
MiniLM: cosine 0,87, cùng ngưỡng BM25.

## Từng bộ tìm riêng lẻ

Coi cả truy vấn là một khái niệm. Mẫu số 34; từ chối ngoài miền mẫu số 9. "Sau ngưỡng" là số còn
đúng trong 5 ứng viên khi đã áp ngưỡng.

| Bộ tìm | Phần | Top-1 | Recall@5 | Recall@5 sau ngưỡng | Từ chối ngoài miền |
|---|---|---|---|---|---|
| Khớp đúng | dev | 10 | 10 | 10 | 9/9 |
| Khớp đúng | test | 10 | 10 | 10 | 9/9 |
| BM25 | dev | 24 | 26 | 22 | 9/9 |
| BM25 | test | 24 | 26 | 23 | 9/9 |
| e5-small | dev | 19 | 23 | 17 | 9/9 |
| e5-small | test | 21 | 22 | 20 | 9/9 |
| MiniLM (SN-040) | dev | 20 | 22 | 21 | 9/9 |
| MiniLM (SN-040) | test | 16 | 18 | 15 | 9/9 |

## Cả dịch vụ

| Cấu hình | Phần | Top-1 | Recall@5 | Từ chối ngoài miền | Đồng nghĩa đúng |
|---|---|---|---|---|---|
| Từ điển + BM25 | dev | 20/34 | 22/34 | 9/9 | 1/10 |
| Từ điển + BM25 | test, lần đầu | 23/34 | 23/34 | 9/9 | 0/10 |
| + e5-small (đang dùng) | dev | 21/34 | 24/34 | 9/9 | 2/10 |
| + e5-small (đang dùng) | test, lần đầu | 24/34 | **24/34** | 9/9 | 1/10 |
| + MiniLM | dev | 26/34 | 29/34 | 9/9 | 7/10 |
| + MiniLM | test, lần đầu | 25/34 | 25/34 | 9/9 | 3/10 |

Lần chấm test đầu lộ lỗi logic ở `trung thu`: từ vốn không có dấu bị hiểu là gõ thiếu dấu từng
tiếng nên không được tìm cả cụm. Sau khi sửa, không đổi ngưỡng, recall@5 trên test là 24/34, 25/34
và 26/34 theo thứ tự ba cấu hình. Ba số này **không còn là kết quả test độc lập**; số để báo cáo là
số lần đầu. Kết quả dev không đổi.

Truy vấn câu, bản e5-small:

| | dev | test |
|---|---|---|
| Đoạn phải khớp trực tiếp | 12/12 | 17/17 |
| Khớp trực tiếp thừa | 0 | 0 |
| Đoạn phải báo chưa hỗ trợ | 24/25 | 27/27 |

Đoạn dev bị sót là `cổ phiếu`: từ điển bắt được `cổ`, chỉ còn `phiếu` được báo. Đây là giới hạn của
khớp dài nhất khi không tách từ.

## Độ trễ và bộ nhớ

| | p50 | p95 |
|---|---|---|
| Khớp đúng | < 0,1 ms | < 0,1 ms |
| BM25 | 0,5 ms | 0,9 ms |
| Mã hoá e5-small + tìm trong RAM | 6,3 ms | 6,8 ms |
| Mã hoá MiniLM + tìm trong RAM | 5,9 ms | 6,5 ms |
| Cả dịch vụ, e5-small + pgvector thật | 8,7 ms | 12,6 ms |

Đo trong tiến trình, trên phần test, 3 lượt mỗi truy vấn, không gồm HTTP. Tiến trình tăng từ 54 MB
lên 1.462 MB sau khi nạp e5-small và mã hoá 1.182 nhãn, đỉnh 1.671 MB (gồm cả torch và tệp trọng số
được ánh xạ). MiniLM: 1.401 MB, đỉnh 1.614 MB. Nạp model mất khoảng 8 giây. Bộ nhớ trong container
API: **NOT VERIFIED**.

## Nhận xét

- Phần chắc chắn của tra cứu đến từ từ điển và BM25. e5-small chỉ thêm 1–2 truy vấn trên 34.
- e5-small dồn cosine của từ đơn vào khoảng 0,81–0,94, câu ngoài miền cao nhất trên dev là 0,874,
  nên ngưỡng an toàn loại luôn nhiều từ đồng nghĩa đúng.
- MiniLM tốt hơn ở đồng nghĩa trong dịch vụ đầy đủ, nhưng hay gợi ý sai với điểm rất cao trên test
  (`diễm lệ` → trầy xước 0,96; `xin chao` → con hoẵng 0,95). Chưa đủ căn cứ để đổi D8.
- Mọi gợi ý sai đều ở dạng cần xác nhận và đoạn gốc vẫn được tô là chưa hỗ trợ.

## Tái lập

```
python -m ml.retrieval_eval.fetch_model <models> --model e5-small   # và minilm
python -m ml.retrieval_eval.run --model-dir <models> --tune          # chỉ dev
python -m ml.retrieval_eval.run --model-dir <models> --split test
python -m ml.retrieval_eval.run --model-dir <models> --split test --model minilm --semantic-min 0.87
```

| Model | Revision | Tiền xử lý |
|---|---|---|
| `intfloat/multilingual-e5-small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | `query: ` / `passage: `, mean pooling, L2 |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` | không tiền tố, mean pooling, L2 |

SHA-256 từng tệp model nằm trong `src/signora/retrieval/embedding.py` và
`ml/retrieval_eval/models.py`.
