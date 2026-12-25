# Nhận diện một ký hiệu: đặc trưng, mô hình, giao thức chạy

Mã: `src/signora/features`, `src/signora/bundle`, `ml/train`, `ml/eval`. Cấu hình duy nhất: `configs/experiment.json` (`exp-2`).

**Trạng thái (25/12/2026):** đã huấn luyện 21/21 run trên VieSign ở commit `4eaec73`, khoá mô hình (freeze `bf3768a0d812`) và chấm test một lần. Số đo nằm ở [báo cáo](../report/bao-cao.md) mục 8 và [thẻ mô hình](model-card.md).

## 1. Tiền xử lý (`feat-2`)

Train, validation, test và API gọi cùng hàm `signora.features.prepare`.

1. Điểm mask False không được dùng để tính. Toạ độ tỷ lệ ảnh vượt ±10 coi là mất điểm.
2. Đổi sang pixel: x nhân width, y nhân height. Gốc là điểm giữa hai vai theo từng frame, nội suy qua frame mất vai. Đơn vị là bề rộng vai trung vị của clip.
3. Bỏ phần đầu và cuối không thấy bàn tay nào, rồi bỏ tay nghỉ còn thấy ở hai đầu (mục dưới).
4. Lấy mẫu lại đều theo `t_ms`: 32 mẫu cho SVM, 64 mẫu cho mạng. Không nội suy qua khoảng mất điểm dài hơn 400 ms; các mẫu đó giữ mask False.
5. Bỏ z mặc định (`use_z=false`): z của pose và của tay khác gốc và nhiễu.

**Cắt tay nghỉ.** Tab "Một từ" gửi cả đoạn từ Bắt đầu tới Kết thúc, nên tay nghỉ trong khung từng chiếm chỗ của ký hiệu trong 64 mẫu. `prepare` đo tốc độ tay bằng `MotionMeter`, cùng phép đo với bộ phân đoạn:

- Tay hạ (dưới hông, hoặc thấp hơn vai 1,6 lần bề rộng vai khi không thấy hông) ở hai đầu: bỏ hết.
- Tay còn giơ nhưng yên: giữ 200 ms sát phần chuyển động, bỏ phần xa hơn. Nhiều ký hiệu kết thúc bằng thế giữ tay có nghĩa, nên thế tay cuối luôn còn.
- Chuyển động là đoạn đạt 0,6 vai/giây (khoảng 0,24 m/s), kéo dài tới khi chậm hơn 0,3 vai/giây, và dài ít nhất 150 ms để một frame landmark giật không được tính.
- Không cắt gì ở giữa. Ký hiệu tĩnh, hoặc phần còn lại dưới 250 ms hay dưới 5 frame có tay, thì giữ nguyên như chưa cắt; bước này không tạo thêm lý do từ chối.

Các hằng số đặt theo lý lẽ vật lý, không dò trên dữ liệu, và nằm trong `FeatureConfig` nên được ghi vào bundle. Bundle `feat-1` bị từ chối khi nạp. Trên 2.344 clip train của 447 lớp: 16,0% clip bị cắt, 8,7% bị cắt hơn 10% thời lượng, 0,6% hơn một nửa; số clip bị từ chối giữ nguyên 31.

Đo trên dữ liệu **tổng hợp** (30 lớp, 150 clip test, 3 seed, 60 epoch; chỉ để kiểm cơ chế, không phải kết quả nhận diện), top-1 khi thêm 1 s tay nghỉ còn thấy ở mỗi đầu, `feat-1` → `feat-2` kèm tăng cường chèn nghỉ: GRU 0,58 → 0,92, TCN 0,40 → 0,98, ST-GCN 0,43 → 0,99, SVM 1,00 → 1,00. Clip sát ký hiệu giữ mức 0,996–1,000.

| Lý do từ chối | Điều kiện |
|---|---|
| `too_short` | dưới 6 frame hoặc dưới 250 ms |
| `too_long` | trên 20 s (clip dài nhất trong kho là 17,48 s) |
| `no_shoulders` | thấy đủ hai vai ở dưới 20% số frame, hoặc hai vai trùng nhau |
| `no_hands` | dưới 5 frame có tay, hoặc phần có tay ngắn hơn 250 ms |

Clip bị từ chối trong val/test vẫn nằm trong mẫu số và tính là sai. Clip bị từ chối trong train bị bỏ và được đếm trong `run.json`.

## 2. Bốn phương pháp

- **SVM RBF** (một-đối-một, `class_weight=balanced`): 1.029 đặc trưng gồm trung bình theo 8 đoạn thời gian, độ lệch chuẩn, min, max của vị trí khuỷu/cổ tay, vận tốc cổ tay, hình bàn tay tương đối cổ tay, tỷ lệ thấy tay và thời lượng. Scaler và PCA (tối đa 128 chiều) chỉ fit trên train. Lưới C {1, 3, 10, 30, 100} × gamma {0,1; 0,3; 1; 3} lần `scale`.
- **GRU** hai chiều một lớp 128, **TCN** 5 khối giãn 128 kênh, **ST-GCN nhỏ** 6 khối 48/96 kênh. Đầu vào 7 kênh mỗi điểm: vị trí, vận tốc, vị trí cục bộ (tay theo cổ tay, pose theo điểm cha), mask.
- Đồ thị ST-GCN công bố ở `signora/features/graph.py`: cây 67 nút gốc ở mũi, vai nối mũi, cổ tay pose nối cổ tay bàn tay, mỗi ngón một chuỗi từ cổ tay; thêm cạnh vai–vai và hông–hông. Ba ma trận: tự nối, hướng về gốc, hướng ra ngoài; có trọng số cạnh học được.

## 3. Ngân sách và chống quá khớp

SI447 có trung vị 4 clip train mỗi lớp (nhỏ nhất 1, lớn nhất 22), nên:

- mạng nhỏ (khoảng 0,5–0,7 triệu tham số), dropout 0,3–0,5, AdamW weight decay 0,05, label smoothing 0,1;
- mất cân bằng lớp xử lý bằng logit adjustment (cộng log tần suất lớp khi học), không lặp lại clip hiếm;
- tăng cường chỉ cho train: xoay ±10°, co giãn ±10%, dịch, nhiễu, cắt/co giãn thời gian, che tạm một tay, chèn tới 1 s tay nghỉ hoặc giữ tay ở mỗi đầu, giảm xuống tới 10 fps. Mọi phép tất định theo seed và epoch. SVM không có tăng cường. **Không lật ngang.**

Mỗi mạng một cấu hình cố định, cùng ngân sách: tối đa 200 epoch, dừng sớm sau 40 epoch không tăng macro-F1 validation, lô 64. Ba seed 0, 1, 2. SVM tất định nên một run. Không dò siêu tham số cho mạng.

## 4. Ngưỡng và ngoài vocab

- Quy ước: điểm cao nghĩa là thuộc vocab. Mạng dùng `max_softmax`, SVM dùng `margin` (điểm lớp nhất trừ lớp nhì). Điểm chưa hiệu chuẩn, không gọi là xác suất đúng.
- Ngưỡng chọn trên validation, cực đại P(nhận và đúng | trong vocab) − P(nhận | ngoài vocab); hoà thì lấy ngưỡng cao hơn.
- Báo AUROC, FAR, coverage và độ đúng trong phần được nhận, kèm mẫu số.

## 5. app-demo

Kiến trúc có macro-F1 validation trung bình cao nhất trên `evaluation-subset` được chọn cho app (chỉ một chiều evaluation → app). Lượt một học trên app-train và dừng sớm theo app-dev. Lượt cuối học app-train cộng app-dev thuộc SI447-train với đúng số epoch đã chọn. Ngưỡng chọn lại trên phần app-dev không chung người với lượt cuối; phần này dưới 20 clip thì kế thừa ngưỡng cũ và ghi `heuristic`. Từ bổ sung không có clip dev, nên ngưỡng không nói gì về riêng các từ đó.

## 6. Lệnh

```powershell
# 0. Khoá phân đoạn cho từng nhánh rồi commit (docs/data/segmentation.md). Bỏ qua thì dùng heuristic.
# 1. Cần manifests/GATE_OPEN.json do An ký sau khi xem tay (lệnh in sẵn mẫu khi thiếu).
python -m ml.train.run_all --stage validation --vocab evaluation-subset evaluation-447 app-demo
# 2. Khoá run, checkpoint, ngưỡng, chuỗi, video tự quay. Thiếu run thì thêm --missing-reason.
python -m ml.eval.freeze --recordings <mốc.csv> --videos <thư mục>   # chưa có thì --no-recordings
# 3. Chấm test đúng các bundle đã khoá; bảng ở D:/signora-derived/runs/test/.
python -m ml.eval.score_test
# 4. WER và ranh giới cho từng bundle đã khoá (docs/data/segmentation.md); bảng ở bước 3 tự cập nhật.
python -m ml.sequences.evaluate --cache D:/signora-derived/keypoints --vocabulary evaluation-subset --role test --bundle <bundle>
```

`freeze.json` (`signora-freeze-v2`) ghi: từng run với seed, vai trò, hash `run.json` và bundle, ngưỡng, cấu hình phân đoạn; danh sách run dự kiến và run còn thiếu; seed, ngân sách; hash manifest, bốn tệp chuỗi, tệp mốc và video tự quay. Lệnh chấm kiểm lại tất cả và dừng khi có gì khác. Không có video tự quay lúc freeze thì tệp ghi rõ là chưa có, và không thêm sau được.

Bảng test ngoài macro-F1 và Top-1 còn có hai chỉ số báo cáo thêm, chốt trước khi freeze. Chúng không tham gia chọn mô hình, ngưỡng hay run:

- **Top-3**: nhãn đúng nằm trong ba nhãn điểm cao nhất, lấy từ chính `predict()` của API. Không xét ngưỡng từ chối. Clip bị pipeline từ chối tính là sai, như Top-1.
- **Theo từng người test**: số clip, số lớp có mẫu, số clip hỏng, số đúng và Top-1 (`per_signer.csv` và bảng trong `tables.md`). Người ghi bằng mã trong manifest. Số clip mỗi người chênh nhau nhiều, nên luôn đọc Top-1 cùng số clip.

Thêm `--synthetic` vào các lệnh để chạy thử trên dữ liệu tổng hợp ở thư mục riêng. Lệnh 1 dừng lúc nào cũng chạy tiếp được. Sau freeze, thư mục kết quả không nhận thêm run. Mỗi lần chấm test ghi một dòng vào `test-access.jsonl`.

MLflow lấy URI từ `MLFLOW_TRACKING_URI`, mặc định sqlite ở `D:/signora-derived/mlflow`. Registry tách `signora-eval-subset`, `signora-eval-447`, `signora-app-demo`.

Khi có sự cố ở lệnh 1:

- **Lúc khởi động** lệnh kiểm nguồn điện (cảnh báo phải cắm sạc), MLflow, tệp khoá phân đoạn và cache của mọi vocab. MLflow không kết nối được thì dừng ngay; thêm `--no-mlflow` để train trước.
- **MLflow lỗi giữa chừng** không làm hỏng run: `run.json` được ghi trước, trạng thái MLflow nằm ở `mlflow.json` bên cạnh. Đẩy bù: `python -m ml.train.tracking --runs-root D:/signora-derived/runs`, chạy được cả sau freeze.
- **Một vocab thiếu cache** chỉ làm vocab đó `failed`. app-demo cần evaluation-subset xong.
- **Hết bộ nhớ, lỗi driver GPU, tệp bị giữ**: run tự thử lại một lần từ checkpoint. Lỗi khác ghi vào `failed.json`, chạy lại cùng lệnh để thử lại.
- **Chạy tiếp bằng mã khác**: cảnh báo, và `fit.code_shas` trong `run.json` liệt kê mọi phiên bản mã đã học run đó.
- **Khoá phân đoạn app sau khi app-demo đã chạy**: thêm `--redo-app-demo`. Bản cũ được dời sang `app-demo/superseded/`, evaluation không phải train lại. Khoá phân đoạn evaluation sau khi evaluation đã chạy thì phải dùng `--runs-root` mới.

## 7. Bundle

Thư mục gồm `bundle.json`, một tệp trọng số (`svm.npz` hoặc `weights.pt`) và `provenance.json`. `load_bundle` kiểm sha256 trên chính các byte sẽ đọc, chặn tệp thiếu/thừa, sai vai trò (`expected_role`) và sai digest tin cậy (`expected_digest`). Không dùng pickle. Bundle cho test tích hợp API/app:

```powershell
python -m ml.train.synthetic_bundle --out <thư mục mới> --samples <mẫu.json>
```

`provenance.json` ghi lệnh tái lập, seed, SHA mã, hash cấu hình và manifest; tệp được liệt kê trong `files` nên digest phủ cả nó. Bundle cũ không có tệp này vẫn nạp được. Cùng lệnh đó nằm ở `reproduce_command` trong `run.json` và trong tham số của run MLflow. Để tái lập: checkout đúng `code_sha`, chạy lệnh, rồi so `val_metrics` trong thư mục `runs-reproduce`.

Bàn giao cho B (chỉ ghi ra máy, không gửi đi đâu):

```powershell
python -m ml.train.handover --vocab app-demo --alias demo --version <n> --out D:/signora-derived/ban-giao/<tên>
```

Lệnh tải phiên bản đó, kiểm digest và vai trò, đặt alias, tải lại theo alias rồi xuất `bundle/` và biên bản `handover.json`, và in digest. Gói chỉ có `bundle.json`, trọng số suy luận và `provenance.json`; bundle có tệp khác hoặc thiếu lệnh tái lập thì bị từ chối và alias giữ nguyên. Gửi digest qua kênh khác với kênh gửi gói.

## 8. Thời gian dự kiến

Đo 24/12/2026 bằng `python -m ml.train.benchmark` trên dữ liệu tổng hợp cỡ ba vocab, RTX 5060 Laptop 8 GB, 3 epoch mỗi mạng (đã bỏ lượt khởi động CUDA). Đây là đo tốc độ, không phải chất lượng.

| Vocab | Đọc cache | SVM (20 cấu hình) | GRU | TCN | ST-GCN nhỏ |
|---|---|---|---|---|---|
| evaluation-subset | 56 s | 2 s | 0,79 s/epoch | 0,87 s/epoch | 3,30 s/epoch |
| evaluation-447 | 116 s | 100 s | 2,23 s/epoch | 2,47 s/epoch | 7,61 s/epoch |
| app-demo, lượt chọn / lượt cuối | 53 s | 2 s | 0,75 / 0,77 s/epoch | 0,88 / 0,92 s/epoch | 2,44 / 2,45 s/epoch |
| VRAM đỉnh (447) | | CPU | 444 MB | 264 MB | 3.241 MB |

Trần cả lịch, mọi mạng chạy đủ 200 epoch:

| Phần | Phút |
|---|---|
| Đọc và chuẩn hoá cache ba vocab | 4 |
| Ma trận evaluation: 2 SVM, 18 run mạng | 174 |
| app-demo: hai lượt fit của kiến trúc chậm nhất (ST-GCN) | 16 |
| Dự phòng chạy lại từ đầu run dài nhất (ST-GCN 447) | 25 |
| **Tổng** | **219 (khoảng 3,7 giờ)** |

- Dừng sớm sẽ rút ngắn. Tự thử lại đi tiếp từ checkpoint của epoch gần nhất nên thường rẻ hơn mức dự phòng một run.
- Đọc cache đo 27 ms/clip trên tệp tổng hợp 0,76 MB vừa ghi, còn nằm trong RAM; đọc lần đầu từ ổ đĩa có thể chậm hơn.
- RAM đỉnh của tiến trình đo là 2,8 GB. Chưa gồm chấm validation bằng CPU, ghi MLflow, chấm test.
- **Chạy thật 25/12/2026:** cả lịch 21 run hết 2 giờ 49 phút, ngắn hơn trần nhờ dừng sớm. RAM đỉnh của tiến trình khoảng 6,6 GB.
