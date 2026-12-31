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

| File | Chức năng | Mức kế thừa | Nguồn |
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

Các bảng xếp theo thứ tự hàm nằm trong file, không phải thứ tự chạy. Thứ tự chạy xem ở sơ đồ **Thứ tự gọi** ngay dưới mỗi bảng.

### `models/swin_transformer.py` ← VSwin

| Phần | Chức năng | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|---|
| `Mlp` | Hai lớp Linear xử lý riêng từng token, đứng sau attention | 23 | 17 | Không |
| `window_partition` | Cắt khối video thành các window nhỏ 8×7×7 để tính attention trong từng window | 44 | 38 | Không |
| `window_reverse` | Ghép các window lại thành khối video như cũ | 59 | 53 | Không |
| `get_window_size` | Thu nhỏ window khi khối video nhỏ hơn window | 77 | 71 | Không |
| `WindowAttention3D` | Cho các token trong cùng window trao đổi thông tin, cả theo thời gian lẫn không gian | 93 | 87 | Không đổi cách tính |
| `SwinTransformerBlock3D` | Một block Swin: attention trong window (có hoặc không dịch window), rồi `Mlp` | 178 | 172 | Không đổi cách tính |
| `PatchMerging` | Gộp 2×2 token cạnh nhau: H, W giảm một nửa, số kênh gấp đôi, thời gian giữ nguyên | 283 | 277 | Không |
| `compute_mask` | Khi dịch window, chặn các token vốn không nằm cạnh nhau nhìn thấy nhau | 323 | 317 | Không |
| `BasicLayer` | Một stage: chạy nhiều block liên tiếp, cuối stage 1–3 thì gộp patch | 338 | 332 | Trả thêm feature trước khi gộp patch |
| `PatchEmbed3D` | Cắt clip thành token 2×4×4, mỗi token thành vector 96 số | 424 | 416 | Không |
| `SwinTransformer3D` | Encoder hoàn chỉnh: patch embed + 4 stage | 466 | 459 | Đầu vào 11 kênh; mặc định 2×4×4 và (8,7,7); bỏ mmcv/mmaction và phần nạp trọng số ImageNet |
| `forward_features` | Chạy encoder và lấy ra feature của cả 4 stage cho Mask2Former | 595 | – | **Viết mới:** trả feature của cả 4 stage |

**Thứ tự gọi:**

```text
Lúc tạo model (1 lần):      SwinTransformer3D.__init__
                            ├─ PatchEmbed3D
                            └─ BasicLayer × 4
                               ├─ SwinTransformerBlock3D × (2, 2, 6, 2)
                               │    └─ WindowAttention3D, Mlp
                               └─ PatchMerging (stage 1–3)

Mỗi lần đưa clip vào:       clip (B, 11, 32, 256, 256)
                                     ↓
                            PatchEmbed3D             → token (B, 96, 16, 64, 64)
                                     ↓
                            BasicLayer × 4           → mỗi lần là một stage:
                              │
                              ├─ get_window_size       → window và độ dịch thật sự dùng
                              ├─ compute_mask          → token nào không được nhìn nhau khi dịch window
                              ├─ SwinTransformerBlock3D × số block
                              │     block 1, 3, 5: không dịch window
                              │     block 2, 4, 6: có dịch window
                              │     │
                              │     ├─ window_partition    → cắt thành các window
                              │     ├─ WindowAttention3D   → token trong window trao đổi thông tin
                              │     ├─ window_reverse      → ghép window lại
                              │     └─ Mlp                 → xử lý riêng từng token
                              │
                              ├─ giữ lại feature của stage (F1, F2, F3, F4)
                              └─ PatchMerging          → H, W giảm một nửa (stage 1–3)

Ai gọi phần nào:            Pretrain  → encoder trong modeling_pretrain.py tự chạy 4 stage, dùng F4
                            Dùng ở v4 → forward_features, trả cả F1–F4
```

### `models/modeling_finetune.py` ← MAEv2 `models/modeling_finetune.py`

| Phần | Chức năng | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|---|
| `DropPath` | Khi train, ngẫu nhiên bỏ qua một nhánh của block để giảm overfit | 22 | 33 | Không |
| `Mlp` | Hai lớp Linear xử lý riêng từng token, đứng sau attention | 37 | 48 | Không |
| `Attention` | Cho mọi token nhìn thấy nhau, không chia window | 63 | 142 | Không đổi cách tính |
| `Block` | Một block ViT: `Attention` rồi `Mlp`; decoder xếp 4 block này | 119 | 198 | Bỏ lựa chọn `cos_attn` |
| `get_sinusoid_encoding_table` | Tạo bảng vị trí để decoder biết mỗi ô nằm ở đâu trong clip | 175 | 302 | Không đổi cách tính |

**Thứ tự gọi:**

```text
Lúc tạo model (1 lần):      get_sinusoid_encoding_table → bảng vị trí của 1.024 ô

Mỗi lần decoder chạy:       Block × 4
                              ├─ Attention  → mọi ô nhìn thấy nhau, cộng với đầu vào
                              └─ Mlp        → xử lý riêng từng ô, cộng với đầu vào
                                              (DropPath: decoder đang để 0 nên không bỏ nhánh nào)
```

### `models/modeling_pretrain.py` ← MAEv2 `models/modeling_pretrain.py`

| Phần | Chức năng | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|---|
| `trunc_normal_` | Khởi tạo ngẫu nhiên giá trị ban đầu cho `mask_token` | 29 | 24 | Không |
| `PretrainVideoSwinTransformerEncoder` | Thay token bị che bằng `mask_token`, chạy 4 stage, chỉ trả về các ô nhìn thấy | 33–69 | thay cho class ở 28 | **Viết mới:** Video Swin thay ViT |
| `PretrainVisionTransformerDecoder` | Từ các ô nhìn thấy, đoán lại pixel của các ô bị che | 72 | 147 | Tái tạo 11 kênh thay vì 3 |
| `PretrainVideoSwinTransformer` | Model SSL hoàn chỉnh: nối encoder với decoder | 164 | 239 | Đổi phần khởi tạo cho Video Swin |
| `forward` của model tổng | Encoder → giảm 768 xuống 384 kênh → ghép `mask_token` và vị trí → decoder | 252 | 340 | Giữ nguyên cách tính |
| Hàm tạo model Tiny | Tạo model với cấu hình Swin-T; file train gọi hàm này | 275 | theo mẫu 387 | Cấu hình Swin-T |

Encoder của VideoMAE bỏ hẳn token bị che. Video Swin cần lưới token đầy đủ để chia cửa sổ, nên ở đây token bị che được thay bằng `mask_token` sau patch embed, rồi bỏ ra sau encoder. Ý tưởng thay bằng `mask_token` đến từ **SimMIM/SwinMAE**, không nằm trong ba repo ở `references/`.

**Thứ tự gọi:**

```text
Lúc tạo model (1 lần):      pretrain_videoswinmae_tiny_patch244_window877   ← hàm tạo model Tiny
                                     ↓
                            PretrainVideoSwinTransformer
                              ├─ PretrainVideoSwinTransformerEncoder
                              └─ PretrainVisionTransformerDecoder

Mỗi lần đưa clip vào:       PretrainVideoSwinTransformer.forward(clip, mask)
                                     ↓
                            PretrainVideoSwinTransformerEncoder
                              ├─ đổi trục, cắt token
                              ├─ thay token bị che bằng mask_token
                              ├─ chạy 4 stage
                              └─ bỏ ô bị che          → 256 ô nhìn thấy (B, 256, 768)
                                     ↓
                            encoder_to_decoder        → (B, 256, 384)
                                     ↓
                            ghép 768 mask_token, cộng vị trí → (B, 1024, 384)
                                     ↓
                            PretrainVisionTransformerDecoder
                              ├─ Block × 4
                              └─ lấy 768 ô bị che, Linear → pixel đoán được (B, 768, 22528)
```

### `models/ai01_backbone.py`: viết mới

| Phần | Dòng | Chức năng |
|---|---|---|
| `VideoSwinBackbone` | 22 | Chạy encoder, đưa số time step từ T/2 về T, trả 4 feature map |
| `build_backbone` | 75 | Tạo backbone và nạp checkpoint pretrain |
| `attach_backbone` | 102 | Gắn backbone vào model Mask2Former |

**Thứ tự gọi:**

```text
Lúc chuẩn bị (1 lần):       build_backbone(checkpoint)
                              ├─ tạo VideoSwinBackbone
                              └─ nạp trọng số encoder, bỏ decoder và mask_token
                                     ↓
                            attach_backbone(hf_model, backbone)
                              └─ thay encoder Swin 2D của Mask2Former

Mỗi lần Mask2Former chạy:   VideoSwinBackbone.forward(32, 11, 256, 256)
                                     ↓
                            thêm chiều batch, đổi trục
                                     ↓
                            encoder.forward_features  → 4 feature, mỗi cái 16 mốc thời gian
                                     ↓
                            ConvTranspose3d           → 16 mốc thành 32 frame
                                     ↓
                            LayerNorm                 → 4 feature map (32, C, H, W)
```

### `dataset/`

| Phần | Chức năng | Dòng ở đây | Nguồn | Thay đổi |
|---|---|---|---|---|
| **`masking_generator.py`** | **Tạo mask** | | MAEv2 `dataset/masking_generator.py` | |
| `Cell` | Mẫu che nhỏ, được dịch dần theo thời gian; `RunningCellMaskingGenerator` dùng | 13 | 11 | Không |
| `RandomMaskingGenerator` | Che ngẫu nhiên các ô, mỗi mốc thời gian một kiểu (hiện không dùng) | 33 | 31 | Không |
| `TubeMaskingGenerator` | Che cùng vị trí ở mọi mốc thời gian, để model không nhìn frame bên cạnh mà chép | 58 | 56 | Không |
| `RunningCellMaskingGenerator` | Chọn bớt ô mà decoder phải đoán, để đỡ tốn VRAM (mặc định tắt) | 82 | 80 | Không |
| **`build.py`** | **Tạo dataset từ tham số dòng lệnh** | | MAEv2 `dataset/build.py` | |
| `build_pretraining_dataset` | Tạo tập train | 8 | 16 | Đổi tham số cho dữ liệu AI01 |
| `build_validation_dataset` | Tạo tập val; không khai báo val thì bỏ qua | 26 | – | **Viết mới** |
| **`pretrain_datasets.py`** | **Đọc dữ liệu và tạo clip** | | MAEv2 `dataset/pretrain_datasets.py` và AI01 | |
| `DataAugmentationForVideoSwinMAE` | Lật/xoay clip (chỉ khi train), chuẩn hóa pixel, tạo mask | 23 | MAEv2 22 | Lật/xoay 90° là viết mới |
| `normalize_prepared_image_path` | Đổi đường dẫn trong mapping cho đúng với máy đang train | 76 | AI01 73 | Thêm đổi đường dẫn qua `--path_replace` |
| `read_mapping` | Đọc file `.json`: mỗi well gồm folder và danh sách frame | 87 | AI01 83, 120 | Viết gọn lại |
| `read_list` | Đọc file `.txt`: gom các dòng cùng folder thành một well | 101 | – | **Viết mới:** đọc txt |
| `TimelapseVideoMAE` | Dataset chính: mỗi well là một video | 119 | MAEv2 75 | Đọc `.npy` thay cho video |
| `__getitem__` | Lấy một mẫu: bỏ bớt frame khi train, chọn 32 frame, đọc ảnh, tạo mask | 173 | MAEv2 190 | Theo dữ liệu AI01, bỏ ngẫu nhiên 20% frame theo AI01 230 |
| `_make_dataset` | Lập danh sách well, lọc theo train/val, sắp frame theo thời gian | 211 | MAEv2 268 | Đọc txt hoặc mapping |
| `_load_frame` | Đọc một file `.npy`, kiểm tra đủ 11 lát Z, cắt giữa 256×256 | 229 | – | **Viết mới:** đọc `.npy`; crop giữa theo AI01 443 |
| `_sample_train_indices` | Chọn frame bắt đầu: train thì ngẫu nhiên, val thì lấy đoạn giữa well | 244 | MAEv2 290 | Giữ cách chọn |
| `get_frame_id_list` | Liệt kê 32 frame tính từ frame bắt đầu; thiếu thì lặp frame cuối | 261 | MAEv2 313 | Sửa `<` thành `<=` để lấy được frame cuối |

**Thứ tự gọi:**

```text
Lúc tạo dataset (1 lần):    build_pretraining_dataset / build_validation_dataset
                              ├─ DataAugmentationForVideoSwinMAE   → tạo sẵn TubeMaskingGenerator
                              └─ TimelapseVideoMAE
                                     ↓
                                 _make_dataset                     → danh sách well
                                   ├─ file .json: read_mapping → normalize_prepared_image_path
                                   └─ file .txt : read_list

Mỗi lần lấy 1 mẫu:          TimelapseVideoMAE.__getitem__
                                     ↓
                            bỏ ngẫu nhiên khoảng 20% frame (chỉ khi train)
                                     ↓
                            _sample_train_indices     → bắt đầu từ frame nào?
                                     ↓
                            get_frame_id_list         → 32 frame cụ thể là những frame nào?
                                     ↓
                            _load_frame × 32          → đọc ảnh, cắt giữa 256×256
                                     ↓
                            DataAugmentationForVideoSwinMAE
                              ├─ lật/xoay cả clip (chỉ khi train), chuẩn hóa pixel
                              └─ TubeMaskingGenerator → mask (16, 64)
                                     ↓
                            clip (32, 11, 256, 256) + mask encoder + mask decoder

Không chạy mặc định:        RandomMaskingGenerator
                            RunningCellMaskingGenerator → Cell (chỉ khi --decoder_mask_ratio > 0)
```

### `engine_for_pretraining.py` ← MAEv2 `engine_for_pretraining.py`

| Phần | Chức năng | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|---|
| `get_labels` | Lấy pixel gốc của các ô bị che để làm đáp án | 23 | 66–98 | Tách thành hàm riêng, 11 kênh |
| `compute_loss` | So pixel đoán được với đáp án (MSE), chỉ tính ở ô bị che | 55 | 104–105 | Tách thành hàm riêng |
| `train_one_epoch` | Train một epoch: đoán, tính loss, cập nhật trọng số | 64 | 19 | Thêm `update_freq` theo `engine_for_finetuning.py` 108–131 |
| `validation_one_epoch` | Tính loss trên tập val, không cập nhật trọng số | 183 | – | Tính loss trên val, theo khung `engine_for_finetuning.py` 179 |

**Thứ tự gọi:**

```text
Mỗi epoch:                  train_one_epoch, rồi validation_one_epoch (nếu có tập val)

Mỗi batch khi train:        đặt learning rate, weight decay
                                     ↓
                            get_labels                → đáp án: pixel gốc của các ô bị che
                                     ↓
                            model(clip, mask)         → pixel đoán được
                                     ↓
                            compute_loss              → sai số MSE
                                     ↓
                            backward                  → tính gradient, cộng dồn
                                     ↓
                            đủ update_freq batch      → cập nhật trọng số

Mỗi batch khi val:          get_labels → model → compute_loss   (không cập nhật trọng số)
```

### `optim_factory.py`, `utils.py`, `run_mae_pretraining.py` ← file cùng tên trong MAEv2

| Phần | Chức năng | Dòng ở đây | Dòng ở ref | Thay đổi |
|---|---|---|---|---|
| **`optim_factory.py`** | **Tạo optimizer** | | | |
| `get_parameter_groups` | Chia tham số thành nhóm có và không có weight decay | 15 | 56 | Rút gọn |
| `create_optimizer` | Tạo AdamW từ các nhóm tham số trên | 62 | 103 | Chỉ giữ AdamW |
| **`utils.py`** | **Các hàm phụ trợ khi train** | | | Bỏ deepspeed, EMA |
| `SmoothedValue`, `MetricLogger` | Tính trung bình loss, lr... và in log khi train | 27, 96 | 29, 98 | Kế thừa |
| `TensorboardLogger` | Ghi log cho TensorBoard (chỉ khi có `--log_dir`) | 183 | 185 | Kế thừa |
| `init_distributed_mode` | Thiết lập khi train nhiều GPU; một GPU thì bỏ qua | 261 | 271 | Kế thừa |
| `NativeScalerWithGradNormCount` | Chạy backward với mixed precision, cắt gradient và cập nhật trọng số | 313 | 376 | Tắt scaler khi chạy CPU |
| `cosine_scheduler` | Lịch learning rate: tăng dần lúc warmup, sau đó giảm dần | 371 | 433 | Kế thừa |
| `save_model`, `auto_load_model` | Lưu checkpoint; tự tìm checkpoint mới nhất để train tiếp | 399, 421 | 461, 495 | Bỏ nhánh deepspeed/EMA |
| `multiple_pretrain_samples_collate` | Gom batch khi một clip dùng nhiều mask (`--num_sample` > 1) | 460 | 620 | Kế thừa |
| **`run_mae_pretraining.py`** | **File train chính** | | | |
| `get_args` | Khai báo và đọc tham số dòng lệnh | 33 | 34 | Thêm tham số dữ liệu AI01, val, `update_freq` |
| `get_model` | Tạo model theo tham số | 257 | 255 | Tạo model Video Swin MAE |
| `main` | Chạy toàn bộ: tạo data, model, optimizer, lặp các epoch, lưu checkpoint | 270 | 274 | Thêm val; `--lr` dùng trực tiếp, không nhân theo batch |

**Thứ tự gọi:**

```text
Lúc bắt đầu (1 lần):        get_args                  → đọc tham số
                                     ↓
                            main
                              ├─ init_distributed_mode
                              ├─ get_model                   → model
                              ├─ tạo dataset, DataLoader     → dùng multiple_pretrain_samples_collate
                              │                                nếu --num_sample > 1
                              ├─ create_optimizer
                              │     └─ get_parameter_groups  → nhóm có/không weight decay
                              ├─ NativeScalerWithGradNormCount
                              ├─ cosine_scheduler            → lịch learning rate, weight decay
                              └─ auto_load_model             → có checkpoint cũ thì train tiếp

Mỗi epoch:                  train_one_epoch
                              ├─ MetricLogger → SmoothedValue         → in loss, lr
                              ├─ NativeScalerWithGradNormCount        → backward, cập nhật trọng số
                              └─ TensorboardLogger (nếu có --log_dir)
                                     ↓
                            save_model                → mỗi save_ckpt_freq epoch và epoch cuối
                                     ↓
                            validation_one_epoch      → nếu có tập val
                                     ↓
                            ghi log.txt
```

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
