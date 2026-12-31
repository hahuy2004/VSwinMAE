# Dựa theo references/VideoMAE/run_videomae_vis.py (chỉ theo ý tưởng, code viết lại cho AI01).
"""Lưu ảnh: gốc | bị che | tái tạo, cho vài frame của một well trong tập val."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from einops import rearrange

from dataset import build_validation_dataset
from dataset.pretrain_datasets import AI01_MEAN, AI01_STD
from run_mae_pretraining import get_model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--save_path', default='reconstruction.png')
    parser.add_argument('--index', type=int, default=0, help='well thứ mấy trong val')
    parser.add_argument('--z', type=int, default=5)
    parser.add_argument('--num_show', type=int, default=6, help='số frame hiển thị')
    parser.add_argument('--device', default='cuda')
    opts = parser.parse_args()

    checkpoint = torch.load(opts.checkpoint, map_location='cpu', weights_only=True)
    args = argparse.Namespace(**checkpoint['args'])
    model = get_model(args)
    model.load_state_dict(checkpoint['model'])
    model.to(opts.device).eval()

    dataset = build_validation_dataset(args)
    assert dataset is not None, 'Checkpoint này được train không có tập val'
    img, mask, _ = dataset[opts.index]
    img = img[None].to(opts.device)
    mask = torch.from_numpy(mask).flatten()[None].to(opts.device, torch.bool)
    outputs = model(img, mask).float()

    ori_img = img * AI01_STD + AI01_MEAN  # in [0, 1]
    t, h, w = args.window_size
    p0, p = args.tubelet_size, args.patch_size[0]
    to_patch = 'b (t p0) c (h p1) (w p2) -> b (t h w) (p0 p1 p2) c'
    to_image = 'b (t h w) (p0 p1 p2) c -> b (t p0) c (h p1) (w p2)'
    size = dict(t=t, h=h, w=w, p0=p0, p1=p, p2=p)
    patches = rearrange(ori_img, to_patch, p0=p0, p1=p, p2=p)
    pred = rearrange(outputs, 'b n (p c) -> b n p c', c=img.shape[2])
    if args.normlize_target:
        # Notice: To visualize the reconstruction video, we add the predict and
        # the original mean and var of each patch.
        mean = patches.mean(dim=-2, keepdim=True)
        std = patches.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6
        pred = pred * std[mask][None] + mean[mask][None]
    masked, rec = patches.clone(), patches.clone()
    masked[mask] = 0
    rec[mask] = pred[0]

    rows = [('goc', ori_img), ('bi che', rearrange(masked, to_image, **size)),
            ('tai tao', rearrange(rec, to_image, **size))]
    shown = np.linspace(0, img.shape[1] - 1, opts.num_show).round().astype(int)
    fig, axes = plt.subplots(3, len(shown), figsize=(2.6 * len(shown), 8), squeeze=False)
    for row, (name, video) in zip(axes, rows):
        for axis, frame in zip(row, shown):
            axis.imshow(video[0, int(frame), opts.z].cpu().clamp(0, 1), cmap='gray', vmin=0, vmax=1)
            axis.set_title('%s, frame %d' % (name, frame), fontsize=9)
            axis.axis('off')
    fig.suptitle('%s, Z%02d' % (dataset.clips[opts.index][0], opts.z))
    fig.tight_layout()
    Path(opts.save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(opts.save_path, dpi=110)
    print('Saved', opts.save_path)


if __name__ == '__main__':
    main()
