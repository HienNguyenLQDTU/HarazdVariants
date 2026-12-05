# S4 – Sinh sương cho VOC bằng HazeGen

Dựa trên HazeGen (CVPR 2025, "Learning Hazing to Dehazing"): https://github.com/ruiyi-w/Learning-Hazing-to-Dehazing – https://arxiv.org/abs/2503.19262
README gốc của tác giả: `HazeGen/README_upstream.md`.

## Cài đặt
```
python -m venv .venv
.venv/bin/pip install -r HazeGen/requirements.txt
```
Đã chạy trên RTX 3060 Ti 8 GB, Python 3.10, fp16 (fp32 không vừa 8 GB).

## Dữ liệu và trọng số cần chuẩn bị
- `data/VOC/` – VOC (5 lớp RTTS5), tải tại https://drive.google.com/drive/folders/1wYX85vxswl71ZzB0Za2MBXJOwBMqyGiF
  (ảnh gốc ở `data/VOC/images/<split>/`)
- `HazeGen/weights/v2-1_512-ema-pruned.ckpt` – Stable Diffusion 2.1 base: https://huggingface.co/stabilityai/stable-diffusion-2-1-base
- `HazeGen/weights/stage1.pt` – IRControlNet của HazeGen: https://pan.baidu.com/s/1vbxEwftJC9nUaMXJ-t9sww?pwd=8egg

Bố cục thư mục khi chạy (các script tự tìm thư mục gốc S4):
```
S4/
  HazeGen/   code (đã sửa) + weights/
  scripts/   script chạy
  data/VOC/  dataset
  .venv/
```

## Sinh ảnh
```
sh scripts/gen_dense_light.sh
```
Sinh 2 mức sương cho 10.845 ảnh trong `HazeGen/image_list_10845.txt` (ảnh VOC có ≥1 box không-difficult thuộc 5 lớp RTTS):

| Mức | `--w` (cfg_scale) | Thư mục ra |
|---|---|---|
| Dense | 0.7 | `dense_VOC_haze/<split>/*.png` |
| Light | 1.4 | `ligth_VOC_haze/<split>/*.png` (giữ nguyên tên thư mục đã dùng) |

Tham số chung: stage-1 HazeGen, 50 bước sampling, fp16, prompt `"hazy, foggy, misty, obscure, smoggy."`.
`w` nhỏ hơn cho sương dày hơn (chọn sau khi thử `w` = 0.5 / 0.7 / 1.1 / 1.4 trên 6 ảnh, xem `scripts/try2.sh`, `scripts/try_variants.sh`).
Tên file và thư mục con giống `data/VOC/images/` (đuôi `.png`), nên dùng lại được annotation gốc.
Script chạy tiếp được nếu bị dừng (bỏ qua ảnh đã có), ảnh lỗi ghi vào `<thư mục ra>.failed.txt`.

Lưu ý: không có seed cố định (HazeGen dùng nhiễu ngẫu nhiên của sampler), nên chạy lại sẽ không ra đúng từng pixel.

## Thay đổi so với code gốc
`HazeGen/run_batch_v2.py` (script sinh hàng loạt, viết thêm; code mô hình `diffbir/` giữ nguyên):
- đọc danh sách ảnh từ `--list`, giữ cấu trúc thư mục con, chia shard `--shard/--num_shards`
- `--fp16` (trọng số half + autocast), `--w` để đổi cfg_scale, `--prompt`, `--steps`
- ảnh có cạnh < 512 được phóng lên, giới hạn cạnh dài 1024 để không OOM trên 8 GB; kết quả resize về đúng kích thước gốc
- ghi file kiểu atomic (tmp rồi rename), thử lại 3 lần khi OOM, bỏ qua ảnh đã có
`HazeGen/run_batch.py` là bản đầu (không có `--w`, `--prompt`), dùng bởi `scripts/run_full.sh` để sinh bản mặc định `w=0.85` → `out/hazegen_raw`.

## Các file
- `scripts/gen_dense_light.sh` – sinh 2 mức dense/light (bản dùng cho S4)
- `scripts/run_full.sh` – supervisor chạy `run_batch.py` tới khi đủ ảnh (cron + flock), bản mặc định `w=0.85`
- `scripts/verify.py` – đếm ảnh thiếu; `--deep` kiểm tra đọc được và đúng kích thước, xoá ảnh hỏng
- `scripts/haze_stats.py` – thống kê độ sương (DCP transmission, độ bão hoà, tương phản…) giữa ảnh gốc và ảnh sinh → `haze_stats.csv`
- `scripts/try2.sh`, `scripts/try_variants.sh` – thử các giá trị `w` / prompt trên `HazeGen/list_try6.txt`
- `HazeGen/` – code HazeGen (license Apache-2.0 của tác giả, xem `HazeGen/LICENSE`)
