# Video Swin MAE cho dữ liệu timelapse AI01

Pretrain không cần nhãn cho encoder **Video Swin-T** theo cách của **VideoMAE**, rồi dùng encoder đó
thay backbone Swin 2D trong Mask2Former (notebook v4). Folder này độc lập, không import gì từ
`utils/`, `v1/`, `v2/` hay `video_v1/`.

## 1. Lấy ý tưởng gì từ mỗi paper

| Paper | Ý tưởng dùng ở đây | Nằm ở |
|---|---|---|
| Video Swin (2106.13230) | Token 2×4×4. Attention trong cửa sổ 3D 8×7×7, block sau dịch cửa sổ (4,3,3), nên các frame trao đổi thông tin với nhau. Bốn stage giảm H, W nhưng giữ nguyên trục thời gian | `models/swin_transformer.py` |
| VideoMAE (2203.12602) | *Tube masking*: che cùng vị trí ở mọi frame, nên không thể chép pixel từ frame bên cạnh. Decoder nhẹ (4 block, rộng bằng nửa encoder). MSE trên ô bị che, pixel chuẩn hóa theo từng ô | `dataset/masking_generator.py`, `models/modeling_pretrain.py`, `engine_for_pretraining.py` |
| VideoMAE V2 (2303.16727) | Code nền của cả pipeline. Che thêm ở decoder để giảm bộ nhớ (có sẵn, mặc định tắt: `--decoder_mask_ratio 0.5` để bật) | như trên |

## 2. Luồng xử lý

```text
Pretrain
clip [B, 32, 11, 256, 256]       (frame trước, Z sau, như đầu vào của AI01)
  → đổi trục, patch_embed 2×4×4  [B, 96, 16, 64, 64]
  → thay token bị che bằng mask_token
  → Video Swin 4 stage           [B, 768, 16, 8, 8]
  → chỉ giữ token nhìn thấy  →  decoder VideoMAE  →  pixel của ô bị che (2×32×32×11)

Fine-tune (v4)
pixel_values [T, 11, 256, 256]
  → Video Swin 4 stage           (T/2 mốc)
  → ConvTranspose3d theo thời gian ở mỗi stage (T/2 → T)
  → 4 feature map [T, 96, 64, 64] [T, 192, 32, 32] [T, 384, 16, 16] [T, 768, 8, 8]
```

Đầu vào và đầu ra lúc fine-tune giống hệt Swin 2D của v4, nên phần sau backbone không phải sửa.

## 3. Khác gì so với code gốc

Các file dưới đây được copy từ `references/` rồi sửa. Chỗ sửa về cách hoạt động có comment `AI01:`.
Có thể so trực tiếp, ví dụ:

```bash
diff ../references/Video-Swin-Transformer/mmaction/models/backbones/swin_transformer.py models/swin_transformer.py
```

| File | Nguồn | Thay đổi chính |
|---|---|---|
| `models/swin_transformer.py` | Video-Swin-Transformer | 3 → 11 kênh; trả feature của cả 4 stage; bỏ mmcv và phần nạp ImageNet |
| `models/modeling_finetune.py` | VideoMAEv2 | Chỉ giữ các khối decoder cần |
| `models/modeling_pretrain.py` | VideoMAEv2 | **Encoder ViT → Video Swin**; decoder và `forward` giữ nguyên cách tính |
| `dataset/masking_generator.py` | VideoMAEv2 | Không đổi |
| `engine_for_pretraining.py` | VideoMAEv2 | 11 kênh, `--update_freq`, thêm loss trên tập val |
| `run_mae_pretraining.py`, `utils.py`, `optim_factory.py` | VideoMAEv2 | Tham số cho AI01, bỏ phần không dùng; `--lr` là giá trị thật, không nhân theo batch size |
| `dataset/pretrain_datasets.py`, `dataset/build.py` | VideoMAEv2 + `dataset.py` của AI01 | Mỗi well là một video; đọc mapping file hoặc `train.txt`; lật/xoay cả clip |
| `models/ai01_backbone.py`, `make_dummy_data.py`, `run_videoswinmae_vis.py`, `test_video_swin_mae.py` | Viết mới | |

Tỉ lệ che là 75% thay vì 90% (lý do ở mục 6). Ngoài ra có hai điểm bắt buộc phải khác paper:

1. **Token bị che.** VideoMAE bỏ hẳn token bị che trước encoder. Swin cần lưới đầy đủ để chia cửa sổ, nên
   ở đây thay chúng bằng `mask_token`, và sau encoder mới bỏ đi. Hệ quả: encoder không được giảm tính toán
   như VideoMAE. Mỗi ô che là 32×32 pixel, bằng một token của stage 4.
2. **Đưa T/2 về T.** Paper phân loại cả video nên không cần. Mask2Former cần mask cho từng frame.

## 4. Chạy

```bash
cd video_swin_v1
pip install -r requirements.txt

# a. Test: gồm so đầu ra với Video Swin gốc, kiểm tra không lộ pixel bị che, gắn vào Mask2Former
python -m unittest test_video_swin_mae -v

# b. Dữ liệu giả cùng cấu trúc dữ liệu thật
python make_dummy_data.py --output dummy_data
python run_mae_pretraining.py --data_path dummy_data/dummy_mapping.json \
    --split_file dummy_data/dummy_splits.json --output_dir output/dummy \
    --batch_size 1 --update_freq 2 --epochs 5 --warmup_epochs 1
```

Dữ liệu thật, từ **mapping file** (chỉ lấy `train_wells`; `val_wells` dùng để tính val loss; `test_wells` không dùng):

```bash
python run_mae_pretraining.py \
    --data_path AI01_phase_1_part1_mapping.json AI01_phase_1_part3_mapping.json \
    --split_file ai01_well_dataset_splits_20260213.json \
    --output_dir output/videoswinmae_tiny \
    --batch_size 2 --update_freq 4 --opt_betas 0.9 0.95 --with_checkpoint
```

Hoặc từ **danh sách ảnh**: `--data_path train.txt --val_data_path val.txt` (thêm `--data_root` nếu đường dẫn
tương đối không tính từ thư mục chứa file txt).

- Hết bộ nhớ GPU: giảm `--batch_size`, tăng `--update_freq`, thêm `--decoder_mask_ratio 0.5`.
- Bị ngắt: chạy lại đúng lệnh cũ, script tự nạp checkpoint mới nhất trong `--output_dir`.
- Nhiều GPU: `torchrun --nproc_per_node=N run_mae_pretraining.py ...`
- Mount khác đường dẫn trong mapping: `--path_replace /mnt/astecbio-data3=/duong/dan/moi`

Xem ảnh tái tạo:

```bash
python run_videoswinmae_vis.py --checkpoint output/videoswinmae_tiny/checkpoint-799.pth --save_path view.png
```

## 5. Gắn vào notebook v4

Chạy sau cell tạo `hf_model` và **trước** cell tạo `Trainer`:

```python
import sys
sys.path.insert(0, '/duong/dan/VSwinMAE')
from video_swin_v1.models.ai01_backbone import attach_backbone, build_backbone

backbone = build_backbone('checkpoint-799.pth')  # để trống '' nếu muốn bản không pretrain để so sánh
attach_backbone(hf_model, backbone)
```

Giữ `batch_size = 1` như v4: mỗi batch phải là các frame liên tiếp của **một** well.

## 6. Cần thử nghiệm thêm

- `--mask_ratio`: mặc định 0.75, tức mỗi mốc che 48/64 ô, còn thấy 16 ô. VideoMAE dùng 0.9 với ô 16×16;
  ở đây ô 32×32 trên ảnh 256×256, nếu che 0.9 thì chỉ còn thấy 7 ô. Có thể thử 0.9 để so sánh.
- `--tubelet_size 1` (token 1×4×4): dùng khi mask ở từng frame bị nhòe giữa hai frame liền nhau. Phải pretrain lại.

## 7. Giấy phép

Video-Swin-Transformer: Apache 2.0. VideoMAEv2: MIT. VideoMAE v1 (CC BY-NC) và SwinMAE (cấm thương mại)
chỉ được tham khảo ý tưởng, không chép code. Giữ nguyên phần ghi nguồn ở đầu file.
