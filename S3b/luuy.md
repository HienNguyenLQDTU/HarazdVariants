# Lưu ý: dataset VOC (clean + 2 mức sương)

Mọi đường dẫn dưới đây là tương đối so với repo root `D:\T10\PHATNet_repo`.
Dataset gốc nằm ở `dataset/VOC/`, copy từ Google Drive
(`https://drive.google.com/drive/folders/1wYX85vxswl71ZzB0Za2MBXJOwBMqyGiF`),
đã đối chiếu đủ và đúng SHA-256 với bản kê `dataset/VOC/statistics/_SUCCESS.json`.

## 1. Số lớp (5 lớp, định dạng COCO)

File categories giống nhau trong mọi annotation (`dataset/VOC/annotations/*.json`):

| id | name |
|----|------|
| 1  | person |
| 2  | bicycle |
| 3  | motorbike |
| 4  | car |
| 5  | bus |

Đây là tập con 5 lớp (taxonomy "RTTS5") rút ra từ 20 lớp gốc của PASCAL VOC.
XML gốc đầy đủ 20 lớp vẫn được giữ ở `dataset/VOC/original_annotations/` để tham khảo/audit,
không dùng để train.

## 2. Ảnh nằm ở đâu

Ảnh gốc (clean, không sương): `dataset/VOC/images/<split>/<tên file>`

| split | số ảnh | annotation tương ứng |
|---|---|---|
| `train_2007` | 2.501 | `dataset/VOC/annotations/train_2007.json` |
| `val_2007`   | 2.510 | `dataset/VOC/annotations/val_2007.json` |
| `test_2007`  | 4.952 | `dataset/VOC/annotations/test_2007.json` |
| `train_2012` | 5.717 | `dataset/VOC/annotations/train_2012.json` |
| `val_2012`   | 5.823 | `dataset/VOC/annotations/val_2012.json` |
| **Tổng** | **21.503** | `dataset/VOC/annotations/all.json` (gộp cả 5 split) |

Ví dụ `file_name` trong annotation: `VOC/images/train_2007/000012.jpg`
(đường dẫn ghi tương đối từ `dataset/`, tức là `dataset/VOC/images/train_2007/000012.jpg`).

## 3. Hai mức sương đã sinh (PHATNet)

Script sinh sương: `PHATNet/gen_fog_voc.py` (chạy bằng `PHATNet_NHHaze20.pth`,
tham khảo haze thật từ `dataset/NHHaze21/haze/`).

Cách làm: với mỗi ảnh clean, chạy PHATNet 1 lần để lấy pattern sương không đồng nhất
từ 1 ảnh haze thật (ảnh tham chiếu cố định theo từng ảnh), ước lượng bản đồ transmission `t`,
rồi tổng hợp lại ảnh theo mô hình tán xạ khí quyển sao cho **transmission trung bình đúng bằng
mục tiêu** (không phải chỉ scale latent T của PHATNet — cách đó không tạo được mức sương dày).

| Mức | Thư mục | Mục tiêu transmission giữ lại | Đạt |
|---|---|---|---|
| Level 1 – Light Fog | `dataset/VOC/image_Level_1_Light_Fog/<split>/<tên file>` | 0,75 ± 0,05 | 10.845/10.845 ảnh đúng mục tiêu |
| Level 3 – Dense Fog | `dataset/VOC/image_Level_3_Dense_Fog/<split>/<tên file>` | 0,50 ± 0,05 | 10.845/10.845 ảnh đúng mục tiêu |

Tên file và cấu trúc thư mục con **giống hệt** `images/`, chỉ đổi thư mục gốc — nên annotation
dùng chung, chỉ cần thay tiền tố đường dẫn:
```
VOC/images/<split>/<name>.jpg                  -> ảnh clean
VOC/image_Level_1_Light_Fog/<split>/<name>.jpg -> ảnh sương nhẹ
VOC/image_Level_3_Dense_Fog/<split>/<name>.jpg  -> ảnh sương dày
```

**Quan trọng:** sương mới chỉ sinh cho đúng 10.845 ảnh nằm trong
`protocols/PA/train_clean.json` + `protocols/PA/val_clean.json` (xem mục 4), **không phải**
toàn bộ 21.503 ảnh của VOC. Ảnh thuộc `test_2007` phần còn lại (ngoài `val_clean`, tức ảnh
không có box) và các ảnh không được PA dùng thì chưa có bản sương.

Thông số chi tiết từng ảnh (ref dùng để sinh, hệ số gamma, transmission đạt được...) nằm ở
`dataset/VOC/fog_levels.csv` (10.845 dòng, cột:
`image, ref, t_phatnet, gamma_light, t_light, dcp_ratio_light, gamma_dense, t_dense, dcp_ratio_dense`).
Ảnh xem nhanh (clean | light | dense) ở `dataset/VOC/fog_levels_sheet.jpg`.

## 4. Annotation dùng để train (protocol PA) — khuyến nghị dùng bộ này

Nằm ở `dataset/protocols/PA/`, định dạng COCO (`bbox`: xywh, 0-based; `difficult_policy` ghi
trong field `info` của từng file):

| File | Ý nghĩa | Số ảnh | Số box | Nguồn ảnh (original_split) |
|---|---|---|---|---|
| `train_clean.json` | tập train, sương "difficult" đã loại | 8.111 | 19.461 | train_2007, val_2007, train_2012, val_2012 |
| `val_clean.json` | tập validation | 2.734 | 6.604 | test_2007 |
| `test_RTTS.json` | tập test trên ảnh sương **thật** (RTTS) | 4.322 | 41.201 | **đã có ảnh trên máy** (xem mục 5) |
| `calibration_train_200.json` | 200 ảnh rút từ `train_clean` để hiệu chỉnh (seed 2026) | 200 | – | – |

Phân bố lớp (ảnh có box / tổng box):

| split | person | bicycle | motorbike | car | bus |
|---|---|---|---|---|---|
| train_clean | 13.256 | 1.064 | 1.052 | 3.267 | 822 |
| val_clean   | 4.528  | 337   | 325   | 1.201 | 213 |
| test_RTTS   | 11.366 | 698   | 1.232 | 25.315| 2.590 |

`train_clean` và `val_clean` không trùng ảnh nhau; đã đối chiếu khớp 100% với
`dataset/VOC/annotations/all.json` (đúng toàn bộ box không-difficult của các ảnh được chọn,
không thừa không thiếu).

Mỗi object trong `annotations` có thêm: `area`, `iscrowd`, `difficult`,
`source_label` (tên lớp gốc trước khi map về 5 lớp), `source_object_id`, `source_attributes`
(`truncated`, `pose`...).

### Cách ghép annotation PA với 3 phiên bản ảnh (clean/light/dense)

`train_clean.json`/`val_clean.json` hiện chỉ trỏ tới `file_name` dạng
`VOC/images/<split>/<name>.jpg` (bản clean). Để train với cả 3 mức, cần tự thay tiền tố đường
dẫn như mục 3 khi load ảnh (annotation — bbox, category — dùng chung, không đổi), hoặc sinh
thêm 2 bản JSON copy (đổi `file_name`) trỏ sang `image_Level_1_Light_Fog` /
`image_Level_3_Dense_Fog` nếu muốn 3 file JSON riêng.

## 5. Phần chưa sẵn sàng / cần lưu ý

- **RTTS (test thật) — đã tải đầy đủ** tại `dataset/RTTS/` (1,1 GB; `images/test/` 4.321 file ảnh,
  `annotations/` gồm `all.json`+`test.json`, `original_annotations/` 4.322 XML, `metadata/`,
  `statistics/`). Đã đối chiếu đủ và đúng SHA-256 với bản kê `dataset/RTTS/_SUCCESS.json`
  (8.652/8.652 file khớp, cùng chữ ký `7569b7fd0c69` như VOC). `protocols/PA/test_RTTS.json`
  (4.322 ảnh) đã khớp 100% với `RTTS/annotations/test.json` và toàn bộ ảnh đều tồn tại trên đĩa
  → **dùng được để test ngay**.
  Lưu ý khi dùng: annotation RTTS **giữ nguyên box `difficult`** (11.603/41.201 box), khác với
  train/val của VOC (đã loại difficult). `protocols/_READY.json` ghi RTTS có `bbox_audit`: 6 ảnh
  bị sửa bbox (4 box bị clip, 2 box bị loại), 5 ảnh có kích thước XML không khớp ảnh thật — nên
  đối chiếu `RTTS/metadata/bbox_repairs.csv` và `RTTS/metadata/image_size_mismatches.json` khi
  báo cáo mAP. Có 1 tên file trùng (`RTTS/images/test/CQ_Google_52.png`, 2 mục ảnh khác `id`
  cùng trỏ tới 1 file).
- **Sương chưa sinh cho RTTS:** hiện mới sinh 2 mức sương cho ảnh VOC (mục 3); RTTS vốn đã là
  ảnh sương thật nên không cần sinh thêm.
- **Các protocol khác** (`PB`, `A2I2`, `URHI`) trong `dataset/protocols/` chưa được kiểm tra/
  sinh sương, không thuộc phạm vi lưu ý này.
- **Dữ liệu NHHaze20/NHHaze21** (`dataset/NHHaze20/`, `dataset/NHHaze21/`) không phải một phần
  của VOC — đây là dữ liệu phụ trợ dùng để chạy PHATNet (trọng số `dataset/PHATNet_NHHaze20.pth`)
  và cung cấp ảnh haze tham chiếu khi sinh sương.
- **Bản trùng ngoài `dataset/VOC/`:** `dataset/images/`, `dataset/annotations/`,
  `dataset/metadata/`, `dataset/original_annotations/`, `dataset/original_lists/`,
  `dataset/statistics/` là bản copy gốc trước khi gộp vào `dataset/VOC/` — nội dung giống hệt,
  có thể xoá nếu muốn tiết kiệm dung lượng (~2,3 GB). Tương tự có thể còn `dataset/_voc_src/`
  (3 file `.tar` gốc PASCAL VOC2007/2012) và các file `.zip` tải từ Drive — không cần giữ sau
  khi đã đối chiếu xong.

## 6. Tóm tắt nhanh để train

```
Clean ảnh:  dataset/VOC/images/<split>/<name>.jpg
Sương nhẹ:  dataset/VOC/image_Level_1_Light_Fog/<split>/<name>.jpg   (transmission ~0.75)
Sương dày:  dataset/VOC/image_Level_3_Dense_Fog/<split>/<name>.jpg   (transmission ~0.50)

Annotation train: dataset/protocols/PA/train_clean.json   (8.111 ảnh, 5 lớp)
Annotation val:    dataset/protocols/PA/val_clean.json     (2.734 ảnh, 5 lớp)
Annotation test:   dataset/protocols/PA/test_RTTS.json     (ảnh RTTS thật — đã có ảnh)

→ Cả 2 mức sương chỉ sinh cho đúng 10.845 ảnh = ảnh trong train_clean + val_clean.
```
