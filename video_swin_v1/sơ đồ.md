# Sơ đồ `video_swin_v1`

- **Phần A – Luồng dữ liệu:** ảnh đi qua những bước nào, shape thay đổi ra sao.
- **Phần B – Luồng code:** chạy một lệnh thì file nào gọi file nào, theo thứ tự nào.

Các shape dùng cấu hình mặc định: 32 frame, ảnh 256×256, 11 lát Z, token 2×4×4, che 75%.
`B` là số clip trong batch. Tác dụng và nguồn tham khảo của từng file xem ở [summary.md](summary.md).

## Luồng dữ liệu khi pretrain (1 mẫu - 1 clip)

```text
        32 file .npy, mỗi file (11, 400, 400, 1)
                          │ cắt giữa 256, chuẩn hóa, xếp chuỗi
                          ▼
   ┌─────────────────────────────────────────────┐
   │ INPUT  (1, 32, 11, 256, 256)                ├──────────────────────────┐
   └──────────────────────┬──────────────────────┘                          │
                          │ đổi trục, Conv3d 2×4×4: 2 frame gộp thành 1 mốc │
                          ▼                                                 │
   ┌─────────────────────────────────────────────┐                          │
   │ 16 mốc × 64×64 token × 96 kênh              │                          │
   └──────────────────────┬──────────────────────┘                          │
                          │ che 48/64 khối, thay bằng mask_token            │
                          │ (3.072/4.096 token mỗi mốc,                     │
                          │  16 mốc che cùng vị trí)                        │
                          ▼                                                 │
                                                                            │
   ENCODER: VIDEO SWIN 3D (các mốc nhìn nhau)                               │
   ┌─────────────────────────────────────────────┐                          │
   │ STAGE 1   ×2 block                          │  F1                      │
   │ (1, 96, 16, 64, 64)                         │                          │
   └──────────────────────┬──────────────────────┘                          │
                          │ gộp patch: H, W giảm một nửa                    │
                          ▼                                                 │
   ┌─────────────────────────────────────────────┐                          │
   │ STAGE 2   ×2 block                          │  F2                      │
   │ (1, 192, 16, 32, 32)                        │                          │
   └──────────────────────┬──────────────────────┘                          │
                          │ gộp patch: H, W giảm một nửa                    │
                          ▼                                                 │
   ┌─────────────────────────────────────────────┐                          │
   │ STAGE 3   ×6 block                          │  F3                      │
   │ (1, 384, 16, 16, 16)                        │                          │
   └──────────────────────┬──────────────────────┘                          │
                          │ gộp patch: H, W giảm một nửa                    │
                          ▼                                                 │
   ┌─────────────────────────────────────────────┐                          │
   │ STAGE 4   ×2 block                          │  F4                      │
   │ (1, 768, 16, 8, 8)                          │                          │
   └──────────────────────┬──────────────────────┘                          │
                          │ LayerNorm, trải F4 thành 16×8×8 = 1.024 ô       │
                          │ bỏ 768 ô bị che, chỉ giữ 256 ô nhìn thấy        │
                          ▼                                                 │
   ┌─────────────────────────────────────────────┐                          │
   │ 256 ô nhìn thấy  (1, 256, 768)              │                          │
   └──────────────────────┬──────────────────────┘                          │
                          │ Linear 768 → 384                                │
                          ▼                                                 │
                                                                            │
   DECODER: ViT (mọi ô ở mọi mốc nhìn nhau)                                 │
   ┌─────────────────────────────────────────────┐                          │
   │ Ghép 256 ô nhìn thấy + 768 mask_token       │                          │
   │ cộng vị trí  (1, 1024, 384)                 │                          │
   └──────────────────────┬──────────────────────┘                          │
                          ▼                                                 │
   ┌─────────────────────────────────────────────┐                          │
   │ 4 block ViT  (1, 1024, 384)                 │                          │
   └──────────────────────┬──────────────────────┘                          │
                          │ lấy 768 ô bị che, Linear 384 → 22.528           │
                          ▼                                                 │
   ┌─────────────────────────────────────────────┐                          │
   │ OUTPUT  (1, 768, 22528)                     │                          │
   │ 1 ô = 2 frame × 32×32 pixel × 11 Z          │                          │
   └──────────────────────┬──────────────────────┘                          │
                          │ dự đoán                               ảnh gốc   │
                          │                           chuẩn hóa theo từng ô │
                          ▼                                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  LOSS = MSE, chỉ ở 768 ô bị che, đủ 11 Z và 32 frame → 1 con số              │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **F1, F2, F3 không đi thẳng sang decoder.** Decoder chỉ nhận F4, đúng như VideoMAE. Cả 4 feature map F1–F4 chỉ được lấy ra khi gắn backbone vào v4 (xem A3).
- Decoder chỉ dùng lúc pretrain, xong thì bỏ.

## Nhìn nhanh

```text
 .npy + txt/mapping
        │
        ▼
 ┌──────────────────────────────┐
 │ GIAI ĐOẠN 1: PRETRAIN        │   không cần nhãn
 │ che 75% ─► encoder ─► decoder│
 │ ─► đoán lại phần bị che      │
 └──────────────┬───────────────┘
                │ checkpoint-*.pth
                │ (chỉ lấy encoder, bỏ decoder)
                ▼
 ┌──────────────────────────────┐
 │ GIAI ĐOẠN 2: FINE-TUNE V4    │   có nhãn
 │ ảnh ─► encoder ─► 4 feature  │
 │ map ─► Mask2Former           │
 └──────────────────────────────┘
```

---

# A. Luồng dữ liệu

## A1. Từ file trên đĩa đến một clip

Toàn bộ nằm trong `dataset/pretrain_datasets.py`, riêng mask do `dataset/masking_generator.py` tạo.

```text
 train.txt / val.txt                 mapping.json
 mỗi dòng: <well_id>/<frame>.npy     well_id ─► đường dẫn + danh sách frame
        │ read_list()                       │ read_mapping()
        └─────────────────┬─────────────────┘
                          ▼
        Danh sách well, frame xếp theo thời gian
        (có --split_file thì chỉ giữ well của train hoặc val)
                          │
                          ▼  lấy 1 well
        Bỏ ngẫu nhiên khoảng 20% frame            [chỉ train]
                          │
                          ▼
        Chọn 32 frame liên tiếp trong số còn lại
        train: đoạn ngẫu nhiên │ val: đoạn giữa
        well ngắn hơn 32 frame: lặp lại frame cuối
                          │
                          ▼
        Đọc từng .npy          (11, 400, 400, 1) hoặc (11, 600, 600, 1)
        Crop giữa              (11, 256, 256)
        Ghép 32 frame          (32, 11, 256, 256)
                          │
                          ▼
        Lật / xoay 90°, giống nhau cho mọi frame và mọi Z   [chỉ train]
        Chia 255, chuẩn hóa mean/std
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
   clip (32, 11, 256, 256)      mask trên lưới 16×8×8 = 1024 ô
                                1 ô = 2 frame × 32×32 pixel
                                che 768 ô, giữ 256 ô
                                các mốc thời gian che cùng vị trí (tube)
```

## A2. Từ clip đến loss (pretrain)

```text
 clip (B, 32, 11, 256, 256)                         mask (B, 1024)
   │                                                      │
   ├───────────────────────────────┐                      │
   ▼                               │                      │
 ENCODER  swin_transformer.py + modeling_pretrain.py      │
 ┌─────────────────────────────────┼──────────────┐       │
 │ Đổi trục, patch embed 2×4×4     │              │       │
 │   (B, 96, 16, 64, 64)           │              │       │
 │        ▼                        │              │       │
 │ Token bị che ─► mask_token  ◄───┼──────────────┼───────┤
 │        ▼                        │              │       │
 │ Stage 1  2 block  (B,  96, 16, 64, 64)         │       │
 │        ▼ PatchMerging           │              │       │
 │ Stage 2  2 block  (B, 192, 16, 32, 32)         │       │
 │        ▼ PatchMerging           │              │       │
 │ Stage 3  6 block  (B, 384, 16, 16, 16)         │       │
 │        ▼ PatchMerging           │              │       │
 │ Stage 4  2 block  (B, 768, 16,  8,  8)         │       │
 │        ▼                        │              │       │
 │ LayerNorm, trải ra (B, 1024, 768)              │       │
 │        ▼                        │              │       │
 │ Chỉ giữ ô không che (B, 256, 768)  ◄───────────┼───────┤
 └────────┬────────────────────────┼──────────────┘       │
          ▼                        │                      │
 DECODER  modeling_pretrain.py + modeling_finetune.py     │
 ┌─────────────────────────────────┼──────────────┐       │
 │ Linear 768 ─► 384  (B, 256, 384)│              │       │
 │        ▼                        │              │       │
 │ Thêm 768 mask_token, cộng vị trí  ◄────────────┼───────┤
 │                    (B, 1024, 384)              │       │
 │        ▼                        │              │       │
 │ 4 block ViT        (B, 1024, 384)              │       │
 │        ▼                        │              │       │
 │ Lấy 768 ô bị che, Linear        │              │       │
 │                    (B, 768, 22528)             │       │
 └────────┬────────────────────────┼──────────────┘       │
          │                        ▼                      │
          │          get_labels()  engine_for_pretraining │
          │          pixel gốc của 768 ô bị che  ◄────────┘
          │          chuẩn hóa theo từng ô
          │                    (B, 768, 22528)
          ▼                        ▼
        compute_loss(): MSE giữa hai bên
                      │
                      ▼
        backward ─► cập nhật encoder và decoder
```

- `22528 = 2 frame × 32 × 32 pixel × 11 lát Z`: toàn bộ pixel của một ô.
- Trục thời gian giảm từ 32 xuống 16 ở patch embed, sau đó giữ nguyên. `PatchMerging` chỉ giảm H và W.
- Các frame trao đổi thông tin với nhau qua attention 3D trong cả 12 block của encoder.
- Có hai `mask_token` khác nhau: một ở encoder (96 kênh), một ở decoder (384 kênh).

## A3. Từ ảnh đến 4 feature map (dùng trong v4)

Lúc này không che và không có decoder.

```text
 pixel_values (T, 11, 256, 256)        T frame liên tiếp của 1 well
 hoặc (B, T, 11, 256, 256)
          │  ai01_backbone.py: thêm chiều batch, đổi trục
          ▼
 (B, 11, T, 256, 256)
          │  swin_transformer.py: forward_features()
          ▼
 Patch embed ─► Stage 1 ──► Stage 2 ──► Stage 3 ──► Stage 4
                   │           │           │           │
 T/2 mốc:       96×64×64   192×32×32   384×16×16    768×8×8
                   │           │           │           │
                   ▼           ▼           ▼           ▼
 ai01_backbone.py: ConvTranspose3d, kernel = stride = (2, 1, 1)
                   mỗi stage một lớp riêng, đưa T/2 mốc về T frame
                   │           │           │           │
 T frame:       96×64×64   192×32×32   384×16×16    768×8×8
                   │           │           │           │
                   ▼           ▼           ▼           ▼
 ai01_backbone.py: gộp B và T thành một chiều, LayerNorm từng stage
                   │           │           │           │
                   ▼           ▼           ▼           ▼
 Đầu ra:  (T,96,64,64) (T,192,32,32) (T,384,16,16) (T,768,8,8)
                   └───────────┴─────┬─────┴───────────┘
                                     ▼
                               Mask2Former
```

Nếu đầu vào có `B` clip thì chiều đầu của 4 feature map là `B*T`.

**Bước đưa T/2 về T (`ConvTranspose3d`), ví dụ với 32 frame:**

| Stage | Trước | Sau `ConvTranspose3d` | Đầu ra cho Mask2Former |
|---|---|---|---|
| 1 | (1, 96, **16**, 64, 64) | (1, 96, **32**, 64, 64) | (32, 96, 64, 64) |
| 2 | (1, 192, **16**, 32, 32) | (1, 192, **32**, 32, 32) | (32, 192, 32, 32) |
| 3 | (1, 384, **16**, 16, 16) | (1, 384, **32**, 16, 16) | (32, 384, 16, 16) |
| 4 | (1, 768, **16**, 8, 8) | (1, 768, **32**, 8, 8) | (32, 768, 8, 8) |

- **Vì sao cần:** token 2×4×4 gộp 2 frame thành 1 mốc, còn Mask2Former cần feature cho từng frame.
- **Cách làm:** mỗi mốc tách lại thành 2 frame. Chỉ trục thời gian thay đổi; số kênh, H và W giữ nguyên.
- **Khởi tạo:** ban đầu 2 frame trong cặp nhận cùng một feature; khi fine-tune, lớp này học cách tách chúng ra.
- **Chỉ có khi gắn vào v4.** Lúc pretrain không có lớp này nên nó chưa được pretrain, không được đóng băng khi fine-tune.

---

# B. Luồng code theo các file

## B1. File nào gọi file nào

```text
                    ┌──────────────────────────┐
                    │  run_mae_pretraining.py  │  file train chính
                    └────────────┬─────────────┘
      ┌──────────────┬───────────┼────────────┬──────────────┐
      ▼              ▼           ▼            ▼              ▼
 dataset/       models/     optim_        engine_for_     utils.py
 build.py       modeling_   factory.py    pretraining.py  log, lịch lr,
      │         pretrain.py  AdamW        train/val 1     checkpoint
      ▼              │                    epoch, loss
 dataset/            ├─► models/swin_transformer.py    encoder
 pretrain_           └─► models/modeling_finetune.py   khối decoder
 datasets.py
      │
      ▼
 dataset/
 masking_generator.py
```

`engine_for_pretraining.py` còn dùng `utils.py` (log) và mean/std trong `dataset/pretrain_datasets.py`.

## B2. Thứ tự chạy khi pretrain

Lệnh: `python run_mae_pretraining.py --data_path ... --output_dir ...`

```text
run_mae_pretraining.py
│
├─ 1. get_args()                      đọc tham số
│
└─ main()
   ├─ 2. init_distributed_mode()      utils.py
   │
   ├─ 3. get_model()                  models/modeling_pretrain.py
   │        ├─ tạo encoder            models/swin_transformer.py
   │        └─ tạo decoder            models/modeling_finetune.py
   │
   ├─ 4. tạo tập train, val           dataset/build.py
   │        ├─ tạo bộ sinh mask       dataset/masking_generator.py
   │        ├─ đọc txt/mapping        dataset/pretrain_datasets.py
   │        └─ dừng nếu có well nằm ở cả train và val
   │
   ├─ 5. tạo DataLoader
   ├─ 6. create_optimizer()           optim_factory.py
   ├─ 7. cosine_scheduler()           utils.py
   ├─ 8. auto_load_model()            utils.py
   │        └─ output_dir có checkpoint cũ thì train tiếp
   │
   └─ 9. LẶP TỪNG EPOCH
        ├─ train_one_epoch()          engine_for_pretraining.py
        │     └─ LẶP TỪNG BATCH
        │          a. đặt lr, weight decay
        │          b. lấy clip + mask     dataset/pretrain_datasets.py
        │          c. get_labels()        pixel gốc cần đoán
        │          d. model(clip, mask)   models/modeling_pretrain.py
        │          e. compute_loss()
        │          f. backward            utils.py (NativeScaler)
        │          g. đủ update_freq batch thì cập nhật trọng số
        │
        ├─ save_model()               utils.py ─► checkpoint-<epoch>.pth
        │     └─ mỗi save_ckpt_freq epoch và ở epoch cuối
        ├─ validation_one_epoch()     engine_for_pretraining.py
        │     └─ chỉ chạy khi có tập val; không cập nhật trọng số
        └─ ghi log.txt
```

## B3. Bên trong một lần gọi model

```text
PretrainVideoSwinTransformer.forward()              modeling_pretrain.py
├─ encoder: PretrainVideoSwinTransformerEncoder     modeling_pretrain.py
│    ├─ đổi trục, PatchEmbed3D                      swin_transformer.py
│    ├─ thay token bị che bằng mask_token           modeling_pretrain.py
│    ├─ BasicLayer × 4 stage                        swin_transformer.py
│    │    ├─ SwinTransformerBlock3D × (2, 2, 6, 2)
│    │    │    └─ WindowAttention3D                 attention 3D
│    │    └─ PatchMerging                           stage 1–3
│    └─ chỉ giữ token không che                     modeling_pretrain.py
├─ encoder_to_decoder: Linear 768 ─► 384            modeling_pretrain.py
├─ ghép mask_token + vị trí                         modeling_pretrain.py
└─ decoder: PretrainVisionTransformerDecoder        modeling_pretrain.py
     ├─ Block × 4                                   modeling_finetune.py
     │    └─ Attention, Mlp
     └─ Linear 384 ─► 22528
```

## B4. Gắn backbone vào v4

```text
Notebook v4
├─ 1. build_backbone('checkpoint-*.pth')        models/ai01_backbone.py
│       ├─ tạo SwinTransformer3D                models/swin_transformer.py
│       └─ nạp trọng số encoder, bỏ decoder và mask_token
│
├─ 2. attach_backbone(hf_model, backbone)       models/ai01_backbone.py
│       └─ thay encoder Swin 2D của Mask2Former
│          (gọi TRƯỚC khi tạo optimizer/Trainer)
│
└─ 3. train như v4 cũ
        └─ VideoSwinBackbone.forward()          models/ai01_backbone.py
             ├─ forward_features()              models/swin_transformer.py
             └─ trả 4 feature map ─► Mask2Former
```

Lớp đưa T/2 về T và LayerNorm của stage 1–3 là lớp mới, chưa được pretrain, nên không đóng băng toàn bộ backbone khi fine-tune.

## B5. Các file chạy riêng

```text
make_dummy_data.py              tạo .npy, txt, mapping, split giả
                                chỉ để thử code, không dùng khi có data thật

run_videoswinmae_vis.py         xem ảnh gốc / bị che / tái tạo
├─ đọc checkpoint-*.pth
├─ get_model()                  run_mae_pretraining.py
├─ lấy 1 well của val           dataset/build.py
└─ ghi reconstruction.png

test_video_swin_mae.py          kiểm tra code
├─ gọi dataset/, models/, engine_for_pretraining.py
├─ chạy thử make_dummy_data.py ─► run_mae_pretraining.py ─► run_videoswinmae_vis.py
└─ so encoder với Video Swin gốc trong references/
```
