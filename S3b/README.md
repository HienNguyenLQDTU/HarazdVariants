# S3b – Sinh sương cho VOC bằng PHATNet

Dựa trên PHATNet (ICCV 2025): https://github.com/pp00704831/PHATNet – https://arxiv.org/abs/2507.14826

## Cài đặt
```
pip install torch torchvision opencv-python numpy thop
```

## Dữ liệu cần chuẩn bị (đặt trong `dataset/`)
- `dataset/VOC/` – VOC (5 lớp RTTS5), tải tại https://drive.google.com/drive/folders/1wYX85vxswl71ZzB0Za2MBXJOwBMqyGiF
- `dataset/PHATNet_NHHaze20.pth` – trọng số PHATNet, tải tại https://drive.google.com/drive/folders/15FCWSjL79uNeM5lieVMcwEvGj7AIbzVd
- `dataset/NHHaze21/haze/` – ảnh sương thật dùng làm tham chiếu mẫu sương, tải tại https://drive.google.com/drive/folders/16ykFSBYFrEfssnVxVgz-yyI4iD8cT513

## Sinh ảnh
```
python PHATNet/gen_fog_voc.py --lists dataset/protocols/PA/train_clean.json dataset/protocols/PA/val_clean.json
```
- Level 1 (Light Fog): transmission trung bình 0,75 ± 0,05 → `dataset/VOC/image_Level_1_Light_Fog/<split>/`
- Level 2 (Dense Fog): transmission trung bình 0,50 ± 0,05 → `dataset/VOC/image_Level_3_Dense_Fog/<split>/`
- Thống kê mỗi ảnh: `dataset/VOC/fog_levels.csv`

Tên file và thư mục con giống `dataset/VOC/images/`, nên dùng lại được annotation gốc.
Script chạy tiếp được nếu bị dừng (bỏ qua ảnh đã sinh đủ 2 mức).

## Các file
- `PHATNet/gen_fog_voc.py` – sinh 2 mức sương cho VOC
- `PHATNet/cal_fog_levels.py` – tính lại/kiểm tra mức sương của ảnh đã sinh
- `PHATNet/test_haze_transfer.py` – các hàm dùng chung (DCP transmission, đọc/ghi ảnh)
- `PHATNet/model/PHATNet.py` – kiến trúc mạng
- `luuy.md` – mô tả chi tiết dataset VOC và kết quả sinh
