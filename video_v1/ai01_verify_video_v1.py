"""Check an exported encoder inside a real Mask2Former, with a v4-style [T, 11, H, W] batch."""

import argparse
import os

os.environ.setdefault("USE_TF", "0")

import torch
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

from .ai01_transfer_video_v1 import attach_backbone, load_exported_backbone


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True, help="encoder-last.pt or encoder-best.pt")
    parser.add_argument("--mask2former_config", default="facebook/mask2former-swin-tiny-coco-instance",
                        help="Hub ID or local config directory; downloads configuration, not weights")
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2 to test temporal attention")
    config = Mask2FormerConfig.from_pretrained(args.mask2former_config)
    config.num_labels, config.num_queries = 2, 7
    model = attach_backbone(Mask2FormerForUniversalSegmentation(config), load_exported_backbone(args.encoder))
    model = model.to(args.device).eval()
    encoder = model.model.pixel_level_module.encoder
    images = torch.randn(args.frames, 11, 256, 256, device=args.device)
    merged = encoder(images).feature_maps
    for left, right in zip(merged, encoder(images.unsqueeze(0)).feature_maps):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    changed = images.clone()
    changed[0] += 1
    if torch.equal(encoder(changed).feature_maps[0][1], merged[0][1]):
        raise AssertionError("Changing frame 0 did not affect frame 1: no temporal attention")
    result = model(pixel_values=images)
    print("Feature maps:", [tuple(feature.shape) for feature in merged])
    print("Class logits:", tuple(result.class_queries_logits.shape))
    print("Mask logits:", tuple(result.masks_queries_logits.shape))
    print("PASS: same maps for [T,...] and [1,T,...]; frames exchange information; Mask2Former forward works.")
    print("The notebook's custom BiMamba decoder still needs its own runtime/dependencies.")


if __name__ == "__main__":
    main()
