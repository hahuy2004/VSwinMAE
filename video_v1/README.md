# AI01 Video Swin V1 MAE

SSL trên chuỗi timelapse. Backbone nhìn được thời gian, nhưng trả ra đúng 4 feature
map mà Mask2Former của v4 đang nhận.

```text
[B, T, 11, 256, 256]
  -> patch embedding 1x4x4, che 75% (khối 32x32 px, cùng vị trí ở mọi mốc và mọi Z)
  -> Video Swin V1 Tiny, cửa sổ 8x8x8            bên trong giữ trục T
  -> [B*T,96,64,64] [B*T,192,32,32] [B*T,384,16,16] [B*T,768,8,8]
  -> decoder 2D (utils/ai01_decoder.py)          chỉ dùng khi SSL
  -> [B*T, 11, 256, 256] -> MSE ở vùng bị che, đủ 11 Z
```

| File | Việc |
|---|---|
| `ai01_backbone_video_v1.py` | Backbone 3D, dùng cho cả SSL và v4 |
| `ai01_model_video_v1.py` | Mask, decoder, loss |
| `ai01_data_video_v1.py` | Gom ảnh theo well, lấy chuỗi theo thời gian |
| `ai01_train_video_v1.py` | Lệnh train |
| `ai01_evaluate_video_v1.py` | PSNR, SSIM... trên tập val |
| `ai01_visualize_video_v1.py` | Ảnh gốc / bị che / tái tạo / sai lệch |
| `ai01_transfer_video_v1.py` | Xuất encoder, gắn vào v4 |
| `ai01_verify_video_v1.py` | Kiểm tra encoder đã xuất trong Mask2Former |
| `ai01_learning_video_v1.py` | Nhóm tham số, theo dõi gradient và feature |

## 1. Kiểm tra trước khi train

Chạy từ thư mục gốc của repo, môi trường `utils/ai01_requirements.txt` và
`utils/ai01_requirements_downstream.txt`:

```bash
python -m unittest tests.test_ai01_video_v1 -v
python -m unittest discover -s tests          # v1/v2 vẫn phải như trước
```

Nếu có `torchvision`, một test so attention với bản Video Swin của torchvision; không có thì test đó được bỏ qua.

## 2. Train

Chạy thử vài bước để đo VRAM trước:

```bash
python -m video_v1.ai01_train_video_v1 \
  --manifest Prepared_Dataset/train.txt --val_manifest Prepared_Dataset/validation.txt \
  --output_dir output_ai01_video_v1_smoke --epochs 1 --warmup_epochs 0 --max_steps 3 \
  --gradient_checkpointing
```

`--max_steps` chỉ giới hạn phần train; validation vẫn chạy hết. Train thật:

```bash
python -m video_v1.ai01_train_video_v1 \
  --manifest Prepared_Dataset/train.txt --val_manifest Prepared_Dataset/validation.txt \
  --output_dir output_ai01_video_v1_ssl --epochs 100 --num_workers 4 --gradient_checkpointing
```

- `--batch_size` luôn là 1 vì các chuỗi có thể dài ngắn khác nhau; `--accum_iter` (mặc định 4) cộng dồn gradient.
- `--clips_per_well 4`: mỗi epoch lấy 4 chuỗi ngẫu nhiên từ mỗi well.
- Mặc định bỏ ngẫu nhiên một số mốc giống v4 (33% ở 60 mốc đầu, 10% sau đó). Tắt bằng `--no_frame_drop`.
- Validation chia mỗi well thành các chuỗi liên tiếp, mỗi mốc được tính đúng một lần.
- Loại well thuộc tập val/test của v4 khỏi manifest SSL.

## 3. Xem ảnh tái tạo

```bash
python -m video_v1.ai01_visualize_video_v1 --checkpoint output_ai01_video_v1_ssl/checkpoint-last.pt \
  --val_manifest Prepared_Dataset/validation.txt --clip 0 --z 5 --output clip0_z5.png
```

## 4. Gắn vào v4

Đặt sau khi tạo `hf_model` và `image_processor`, **trước** khi tạo `Trainer`:

```python
import sys
sys.path.insert(0, "/path/to/VSwinMAE")
from video_v1.ai01_transfer_video_v1 import attach_backbone, load_exported_backbone

backbone = load_exported_backbone("output_ai01_video_v1_ssl/encoder-last.pt",
                                  image_processor=image_processor, drop_path_rate=0.1,
                                  gradient_checkpointing=True)
attach_backbone(hf_model, backbone)
```

Mốc so sánh "3D không SSL": `attach_backbone(hf_model, VideoSwinBackbone())`, với
`VideoSwinBackbone` từ `video_v1.ai01_backbone_video_v1`.

- v4 đưa vào `[T, 11, 256, 256]` với batch 1: backbone đọc là **một chuỗi**. Nhiều chuỗi
  trong một batch thì phải đưa `[B, T, 11, 256, 256]`, nếu không các well bị trộn.
- Inference nên chia đoạn 32 mốc như lúc train.
- `encoder-best.pt` được chọn theo loss tái tạo, chưa chắc tốt nhất cho phân đoạn PN.
