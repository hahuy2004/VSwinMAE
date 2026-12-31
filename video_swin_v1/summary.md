# Tổng quan `video_swin_v1`

Repo này pretrain không nhãn (SSL) backbone Video Swin trên ảnh timelapse 11 lát Z. Sau khi pretrain, encoder được dùng thay backbone Swin 2D trong notebook v4 (Mask2Former).

- **Encoder:** Video Swin-T, depths 2-2-6-2, token 2×4×4, window (8,7,7).
- **Cách học:** VideoMAE, che 75% bằng tube mask rồi tái tạo pixel của vùng bị che.
- **Decoder:** ViT của VideoMAEv2, chỉ dùng lúc pretrain.

> **Trạng thái:** code mới qua kiểm tra cú pháp và kiểm tra đọc txt/mapping. Model và bộ test **chưa được chạy**, vì máy viết code không có PyTorch.

## 1. Nguồn tham khảo

| Viết tắt | Nguồn | Dùng để làm gì |
|---|---|---|
| **VSwin** | [`swin_transformer.py`](../references/Video-Swin-Transformer/mmaction/models/backbones/swin_transformer.py) của Video-Swin-Transformer | Code encoder |
| **MAEv2** | [`references/VideoMAEv2/`](../references/VideoMAEv2/) | Code decoder, mask, dataset, vòng train |
| **MAEv1** | [`references/VideoMAE/`](../references/VideoMAE/) | Chỉ lấy ý tưởng, không copy code (license cấm dùng thương mại) |
| **AI01** | `Code/Limit/datasets/dataset.py` | Cách đọc mapping, bỏ frame, crop |

Cột "Mức kế thừa" trong bảng dưới:
- **Kế thừa:** lấy từ ref, sửa ít hoặc không sửa.
- **Kế thừa + thêm:** lấy từ ref, có phần viết thêm.
- **Viết mới:** không lấy code từ ref.

## 2. Tác dụng của từng file

| File | Tác dụng | Mức kế thừa | Nguồn |
|---|---|---|---|
| `run_mae_pretraining.py` | **File train chính:** đọc tham số, tạo data/model/optimizer, chạy các epoch | Kế thừa + thêm | MAEv2 |
| `engine_for_pretraining.py` | Train và val trong một epoch, tính loss | Kế thừa + thêm | MAEv2 |
| `optim_factory.py` | Tạo AdamW, chia nhóm tham số có/không weight decay | Kế thừa | MAEv2 |
| `utils.py` | Log, lịch learning rate, chạy nhiều GPU, lưu/nạp checkpoint | Kế thừa | MAEv2 |
| `models/swin_transformer.py` | Encoder Video Swin | Kế thừa + thêm | VSwin |
| `models/modeling_finetune.py` | Khối ViT dùng trong decoder | Kế thừa | MAEv2 |
| `models/modeling_pretrain.py` | Model SSL: encoder có che token + decoder | Kế thừa + thêm | MAEv2 |
| `models/ai01_backbone.py` | Trả 4 feature map cho Mask2Former của v4 | Viết mới | Gọi lại encoder |
| `dataset/build.py` | Tạo tập train và val | Kế thừa + thêm | MAEv2 |
| `dataset/pretrain_datasets.py` | Đọc txt/mapping và `.npy`, chọn frame, crop, tạo mask | Kế thừa + thêm | MAEv2, AI01 |
| `dataset/masking_generator.py` | Tạo tube mask và mask cho decoder | Kế thừa | MAEv2 |
| `make_dummy_data.py` | Tạo dữ liệu giả có cấu trúc như dữ liệu thật | Viết mới | – |
| `run_videoswinmae_vis.py` | Vẽ ảnh gốc, ảnh bị che, ảnh tái tạo | Viết mới | Ý tưởng từ MAEv1 `run_videomae_vis.py` |
| `test_video_swin_mae.py` | Kiểm tra code, so encoder với file VSwin gốc | Viết mới | – |

`models/__init__.py` và `dataset/__init__.py` chỉ export hàm.

## 3. Tham khảo đoạn nào

Số dòng là dòng bắt đầu của class/hàm, trừ khi ghi khoảng. "–" nghĩa là không có đoạn tương ứng trong ref.

### `models/swin_transformer.py` ← VSwin

| Phần | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|
| `Mlp` | 23 | 17 | Không |
| `window_partition` | 44 | 38 | Không |
| `window_reverse` | 59 | 53 | Không |
| `get_window_size` | 77 | 71 | Không |
| `WindowAttention3D` | 93 | 87 | Không đổi cách tính |
| `SwinTransformerBlock3D` | 178 | 172 | Không đổi cách tính |
| `PatchMerging` | 283 | 277 | Không |
| `compute_mask` | 323 | 317 | Không |
| `BasicLayer` | 338 | 332 | Trả thêm feature trước khi gộp patch |
| `PatchEmbed3D` | 424 | 416 | Không |
| `SwinTransformer3D` | 466 | 459 | Đầu vào 11 kênh; mặc định 2×4×4 và (8,7,7); bỏ mmcv/mmaction và phần nạp trọng số ImageNet |
| `forward_features` | 595 | – | **Viết mới:** trả feature của cả 4 stage |

### `models/modeling_finetune.py` ← MAEv2 `models/modeling_finetune.py`

| Phần | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|
| `DropPath` | 22 | 33 | Không |
| `Mlp` | 37 | 48 | Không |
| `Attention` | 63 | 142 | Không đổi cách tính |
| `Block` | 119 | 198 | Bỏ lựa chọn `cos_attn` |
| `get_sinusoid_encoding_table` | 175 | 302 | Không đổi cách tính |

### `models/modeling_pretrain.py` ← MAEv2 `models/modeling_pretrain.py`

| Phần | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|
| `trunc_normal_` | 29 | 24 | Không |
| `PretrainVideoSwinTransformerEncoder` | 33–69 | thay cho class ở 28 | **Viết mới:** Video Swin thay ViT |
| `PretrainVisionTransformerDecoder` | 72 | 147 | Tái tạo 11 kênh thay vì 3 |
| `PretrainVideoSwinTransformer` | 164 | 239 | Đổi phần khởi tạo cho Video Swin |
| `forward` của model tổng | 252 | 340 | Giữ nguyên cách tính |
| Hàm tạo model Tiny | 275 | theo mẫu 387 | Cấu hình Swin-T |

Encoder của VideoMAE bỏ hẳn token bị che. Video Swin cần lưới token đầy đủ để chia cửa sổ, nên ở đây token bị che được thay bằng `mask_token` sau patch embed, rồi bỏ ra sau encoder. Ý tưởng thay bằng `mask_token` đến từ **SimMIM/SwinMAE**, không nằm trong ba repo ở `references/`.

### `models/ai01_backbone.py`: viết mới

| Phần | Dòng | Tác dụng |
|---|---|---|
| `VideoSwinBackbone` | 22 | Chạy encoder, đưa số time step từ T/2 về T, trả 4 feature map |
| `build_backbone` | 75 | Tạo backbone và nạp checkpoint pretrain |
| `attach_backbone` | 102 | Gắn backbone vào model Mask2Former |

### `dataset/`

| Phần | Dòng ở đây | Nguồn | Thay đổi |
|---|---|---|---|
| **`masking_generator.py`** | | MAEv2 `dataset/masking_generator.py` | |
| `Cell` | 13 | 11 | Không |
| `RandomMaskingGenerator` | 33 | 31 | Không |
| `TubeMaskingGenerator` | 58 | 56 | Không |
| `RunningCellMaskingGenerator` | 82 | 80 | Không |
| **`build.py`** | | MAEv2 `dataset/build.py` | |
| `build_pretraining_dataset` | 8 | 16 | Đổi tham số cho dữ liệu AI01 |
| `build_validation_dataset` | 26 | – | **Viết mới** |
| **`pretrain_datasets.py`** | | MAEv2 `dataset/pretrain_datasets.py` và AI01 | |
| `DataAugmentationForVideoSwinMAE` | 23 | MAEv2 22 | Lật/xoay 90° là viết mới |
| `normalize_prepared_image_path` | 76 | AI01 73 | Thêm đổi đường dẫn qua `--path_replace` |
| `read_mapping` | 87 | AI01 83, 120 | Viết gọn lại |
| `read_list` | 101 | – | **Viết mới:** đọc txt |
| `TimelapseVideoMAE` | 119 | MAEv2 75 | Đọc `.npy` thay cho video |
| `__getitem__` | 173 | MAEv2 190 | Theo dữ liệu AI01, bỏ ngẫu nhiên 20% frame theo AI01 230 |
| `_make_dataset` | 211 | MAEv2 268 | Đọc txt hoặc mapping |
| `_load_frame` | 229 | – | **Viết mới:** đọc `.npy`; crop giữa theo AI01 443 |
| `_sample_train_indices` | 244 | MAEv2 290 | Giữ cách chọn |
| `get_frame_id_list` | 261 | MAEv2 313 | Sửa `<` thành `<=` để lấy được frame cuối |

### `engine_for_pretraining.py` ← MAEv2 `engine_for_pretraining.py`

| Phần | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|
| `get_labels` | 23 | 66–98 | Tách thành hàm riêng, 11 kênh |
| `compute_loss` | 55 | 104–105 | Tách thành hàm riêng |
| `train_one_epoch` | 64 | 19 | Thêm `update_freq` theo `engine_for_finetuning.py` 108–131 |
| `validation_one_epoch` | 183 | – | Tính loss trên val, theo khung `engine_for_finetuning.py` 179 |

### `optim_factory.py`, `utils.py`, `run_mae_pretraining.py` ← file cùng tên trong MAEv2

| Phần | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|
| **`optim_factory.py`** | | | |
| `get_parameter_groups` | 15 | 56 | Rút gọn |
| `create_optimizer` | 62 | 103 | Chỉ giữ AdamW |
| **`utils.py`** | | | Bỏ deepspeed, EMA |
| `SmoothedValue`, `MetricLogger` | 27, 96 | 29, 98 | Kế thừa |
| `TensorboardLogger` | 183 | 185 | Kế thừa |
| `init_distributed_mode` | 261 | 271 | Kế thừa |
| `NativeScalerWithGradNormCount` | 313 | 376 | Tắt scaler khi chạy CPU |
| `cosine_scheduler` | 371 | 433 | Kế thừa |
| `save_model`, `auto_load_model` | 399, 421 | 461, 495 | Bỏ nhánh deepspeed/EMA |
| `multiple_pretrain_samples_collate` | 460 | 620 | Kế thừa |
| **`run_mae_pretraining.py`** | | | |
| `get_args` | 33 | 34 | Thêm tham số dữ liệu AI01, val, `update_freq` |
| `get_model` | 257 | 255 | Tạo model Video Swin MAE |
| `main` | 270 | 274 | Thêm val; `--lr` dùng trực tiếp, không nhân theo batch |

## 4. Sơ đồ các file gọi nhau

`A ─► B` nghĩa là A import hoặc gọi B.

### Pretrain không nhãn

```text
run_mae_pretraining.py                       FILE TRAIN CHÍNH
├─► dataset/build.py                         tạo tập train/val
│     └─► dataset/pretrain_datasets.py       đọc txt / mapping + .npy
│           └─► dataset/masking_generator.py tạo mask
├─► models/modeling_pretrain.py              model SSL
│     ├─► models/swin_transformer.py         encoder
│     └─► models/modeling_finetune.py        khối của decoder
├─► optim_factory.py                         AdamW
├─► engine_for_pretraining.py                train/val một epoch, loss
│     ├─► utils.py
│     └─► dataset/pretrain_datasets.py       chỉ lấy mean/std
└─► utils.py                                 log, lịch lr, checkpoint
      │
      └── ghi ra: checkpoint-*.pth
```

### Dùng backbone đã pretrain trong v4

```text
Notebook v4
└─► models/ai01_backbone.py                  nạp checkpoint-*.pth
      └─► models/swin_transformer.py         encoder (không cần decoder)
            └── 4 feature map ──► Mask2Former
```

### File phụ

```text
make_dummy_data.py                           đứng riêng, không gọi file nào
run_videoswinmae_vis.py
├─► run_mae_pretraining.py                   dùng lại get_model
└─► dataset/                                 lấy clip val, mean/std
test_video_swin_mae.py
├─► dataset/, models/, engine_for_pretraining.py
├─► make_dummy_data.py, run_mae_pretraining.py, run_videoswinmae_vis.py   chạy thử cả quy trình
└─► references/Video-Swin-Transformer        so với encoder gốc
```

### Luồng dữ liệu khi pretrain

Ví dụ với 32 frame, ảnh 256×256, batch B:

```text
txt / mapping ─► well ─► 32 frame .npy ─► clip (B, 32, 11, 256, 256)
  ─► đổi trục, patch embed 2×4×4 ─► che 75% bằng mask_token
  ─► 4 stage Video Swin ─► 1024 token, giữ 256 token không bị che
  ─► decoder ViT ─► tái tạo 768 ô bị che ─► MSE với pixel gốc đã chuẩn hóa
```

## 5. Các phần viết mới

1. **Nối Video Swin với VideoMAE:** `models/modeling_pretrain.py` 33–69 và `forward_features` trong `models/swin_transformer.py`.
2. **Đọc dữ liệu AI01:** đọc txt, đọc `.npy`, crop, lật/xoay trong `dataset/pretrain_datasets.py`.
3. **Backbone cho v4:** `models/ai01_backbone.py`.
4. **Phần phụ:** tính loss trên val, dữ liệu giả, vẽ ảnh tái tạo, test.
