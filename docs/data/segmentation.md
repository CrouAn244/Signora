# Phân đoạn khoảng nghỉ và chuỗi tổng hợp (SN-020)

## Máy trạng thái

`signora.segmentation.PauseSegmenter`: chờ → hoạt động → nghỉ ứng viên → kết thúc. Tốc độ là giá trị lớn nhất giữa cổ tay và trung bình năm đầu ngón, tính theo bề rộng vai/giây trên cửa sổ 100 ms. Tay hạ dưới hông và tay mất dấu quá `max_gap_ms` được coi là đứng yên.

- Bắt đầu khi tốc độ ≥ `start_speed`; đoạn lùi về frame yên cuối cùng, tối đa 300 ms.
- Kết thúc khi yên liên tục ≥ `min_pause_ms`; phần nghỉ không nằm trong đoạn. Giữ tĩnh ngắn hơn thì không cắt.
- Mất dấu tay không tự cắt đoạn. Nếu kéo dài thành nghỉ, đoạn kết thúc ở lúc mất dấu.
- Hai frame cách nhau quá `max_gap_ms` thì chốt đoạn ngay, không nối qua khoảng trống.
- Quá `max_segment_ms` mà vẫn chuyển động thì cắt, phần sau thành đoạn mới.
- Động tác thu tay (≤ 700 ms, từ tay giơ yên xuống tay hạ) bị bỏ. Hệ quả: một ký hiệu rất ngắn bắt đầu từ tay giơ yên và kết thúc bằng hạ tay cũng bị bỏ.

Ngưỡng mặc định trong mã là **heuristic**. Mô hình thật dùng ngưỡng đã khoá ở `configs/segmentation-*.json`.

## Ngưỡng đã khoá (25/12/2026)

Chọn trên 60 chuỗi ghép **validation** của mỗi nhánh, 144 cấu hình, không đọc test:

| Nhánh | `start_speed` | `stop_speed` | `min_active_ms` | `min_pause_ms` | Precision | Recall | F1 ranh giới | Cắt thừa / gộp / bỏ sót | Thẻ sai |
|---|---|---|---|---|---|---|---|---|---|
| evaluation (200 từ) | 0,6 | 0,30 | 450 | 650 | 0,909 | 0,900 | 0,905 | 4 / 5 / 1 | 0 |
| app-demo (213 từ) | 0,4 | 0,14 | 200 | 500 | 0,923 | 0,923 | 0,923 | 3 / 3 / 0 | 0 |

Đây là số trên chính tập dùng để chọn, nên lạc quan; cả hai nhánh **chỉ kiểm trên chuỗi tổng hợp**, chưa có video tự quay. Ngưỡng mặc định đạt F1 0,891 (evaluation) và 0,894 (app-demo) trên cùng chuỗi, tức chỉ kém 0,014 và 0,029. Khi đứng yên thật trước camera: **NOT VERIFIED**.

## Chuỗi tổng hợp

`manifests/sequences/<vocab>.<role>.jsonl`: 60 chuỗi mỗi tệp, 2–5 từ, nghỉ 700–1.500 ms, có từ lặp, đoạn giữ tĩnh và mất dấu tay. Mỗi dòng ghi `tolerance_ms` (300), dung sai ranh giới khi chấm; tệp ghi dung sai khác mã chấm bị từ chối. Mỗi chuỗi chỉ lấy clip của một role. Sinh lại hoặc kiểm: `python -m ml.sequences.manifest [--check]`.

Mốc tham chiếu là phần clip có tốc độ tay trên 15% mức cao của chính clip đó, nhìn cả clip. Quy tắc này dùng cùng phép đo tốc độ với bộ phân đoạn, nên F1 trên chuỗi tổng hợp có thể lạc quan. Tập tự quay (`pause-recording.md`) mới là phép kiểm độc lập. Chuỗi ghép từ nhiều người và chuyển tiếp nội suy, không đại diện cho ký hiệu liên tục tự nhiên.

## Metric

- Ranh giới P/R/F1: ghép một-một, dung sai 300 ms, đầu và cuối đoạn đếm riêng.
- `false_emissions`: đoạn không trùng từ nào. `over`: đoạn thừa của một từ. `under`: ranh giới mất do gộp từ. `missed`: từ không có đoạn.
- WER = (S + I + D) / số từ tham chiếu, luôn gọi là **WER trên chuỗi tổng hợp**. Thẻ chưa chắc tính là sai; đoạn `invalid_input` không tạo từ.
- Số đếm được cộng trên cả tập rồi mới chia.

## Lệnh

Chỉ chạy khi cổng SN-003 đã mở (cả `tune` và `evaluate` đều kiểm chữ ký) và cache có đủ clip val. Lưới gồm 144 cấu hình. Thêm `--synthetic`, bỏ `--cache`, để chạy thử trên keypoint tổng hợp.

```powershell
# Nhánh evaluation: chỉ chọn trên SI447-val.
python -m ml.sequences.tune --cache D:/signora-derived/keypoints --vocabulary evaluation-subset --out configs/segmentation-evaluation.json

# Nhánh app: chọn trên chuỗi ghép app-demo, hoặc trên video tự quay.
python -m ml.sequences.tune --cache D:/signora-derived/keypoints --vocabulary app-demo --out configs/segmentation-app-demo.json
python -m ml.sequences.tune --vocabulary app-demo --recordings <mốc.csv> --videos <thư mục quay> --cache D:/signora-derived/recordings-keypoints --model D:/signora-smoke/models/holistic_landmarker.task --out configs/segmentation-app-demo.json
```

Tệp `--out` được dùng nguyên khi train và phải commit trước khi chạy `ml.train.run_all`. Mỗi nhánh một tệp, ghi vai trò, vocab, hash manifest và hash ví dụ đã dùng. Tệp sai nhánh, sai loại dữ liệu hoặc thuộc manifest cũ bị từ chối; video tự quay không khoá được cho evaluation. Bảng cả lưới ở `*.grid.json`, không commit. Mỗi tệp chỉ đổi fingerprint của nhánh mình.

Chấm cuối (SN-036) chạy sau `ml.eval.freeze`; `tune` không có tuỳ chọn đọc test:

```powershell
python -m ml.sequences.evaluate --cache D:/signora-derived/keypoints --vocabulary evaluation-subset --role test --bundle D:/signora-derived/runs/evaluation-subset/<run>/bundle
```

Bundle phải nằm trong danh sách đã freeze và cấu hình phân đoạn lấy từ bundle, không nhận `--config`. `freeze.json` khoá hash bốn tệp chuỗi, dung sai, cấu hình phân đoạn từng nhánh, tệp mốc và video test tự quay; cái nào khác bản đã khoá thì lệnh dừng. Mỗi lần chấm test ghi một dòng vào `test-access.jsonl`.

Kết quả lưu ở `<runs-root>/test/sequences/<vocab>.<run>.<composed|self_recorded>.json`, kèm `freeze_id`, hash bundle và tệp ví dụ, mẫu số, dung sai. Bảng `test/tables.md` và `test/sequences.csv` tự cập nhật nếu `ml.eval.score_test` đã chạy; run đã khoá mà chưa chấm chuỗi hiện `NOT VERIFIED`. Chấm mọi run của một vocab:

```powershell
Get-ChildItem D:/signora-derived/runs/evaluation-subset -Directory | ForEach-Object {
  python -m ml.sequences.evaluate --cache D:/signora-derived/keypoints --vocabulary evaluation-subset --role test --bundle "$($_.FullName)/bundle"
}
```

Video tự quay (chỉ ranh giới, dùng bundle app-demo) thêm `--recordings`, `--videos`, `--model` như lệnh `tune` ở trên, với `--role test --bundle <bundle app-demo>`. Chỉ chấm được khi đã khoá bằng `ml.eval.freeze --recordings ... --videos ...`.

## Hạn chế đã biết

Với ngưỡng mặc định, bộ phân đoạn cắt đôi một số clip một từ có đoạn giữ tay dài hơn 500 ms ở giữa: 34/782 clip (4,3%) trên mẫu một phần ba SI447-train, và 1 clip không ra đoạn nào. Phép đo này dùng ngưỡng mặc định, chưa đo lại với ngưỡng đã khoá. Tab "Một từ" không qua bộ phân đoạn nên không bị ảnh hưởng.
