"""AI01 Video Swin V1 masked autoencoder.

[B, T, 11, 256, 256] -> tube mask -> VideoSwinBackbone -> four [B*T, C, h, w] maps
-> shared 2D reconstruction decoder -> [B*T, 4096, 176] patches -> masked MSE.
One spatial mask per clip is reused by every frame and every Z.
"""

import torch
from torch import nn
from transformers import SwinConfig

from utils.ai01_decoder import ReconstructionDecoder
from utils.ai01_targets import validate_target_z
from .ai01_backbone_video_v1 import VideoSwinBackbone, VideoSwinConfig


TRAINING_FORMAT = "ai01-video-swin-mae-training-v1"
DEFAULT_VIDEO_TARGET_Z = tuple(range(11))


def decoder_config(config):
    """2D Swin settings for the decoder; window 8 tiles its 16/32/64 grids exactly."""
    return SwinConfig(
        image_size=config.image_size, patch_size=config.patch_size, num_channels=config.num_channels,
        embed_dim=config.embed_dim, depths=list(config.depths), num_heads=list(config.num_heads), window_size=8,
        mlp_ratio=config.mlp_ratio, qkv_bias=config.qkv_bias, layer_norm_eps=config.layer_norm_eps,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, drop_path_rate=0.0,
    )


class AI01VideoSwinMAE(nn.Module):
    def __init__(self, mask_ratio=0.75, mask_group_size=8, norm_pix_loss=False, decoder_depth=2,
                 image_size=256, target_z=DEFAULT_VIDEO_TARGET_Z, window_size=(8, 8, 8),
                 drop_path_rate=0.0, encoder_config=None):
        super().__init__()
        self.config = encoder_config if encoder_config is not None else VideoSwinConfig(
            image_size=image_size, window_size=window_size, drop_path_rate=drop_path_rate)
        if not 0 < mask_ratio < 1:
            raise ValueError("mask_ratio must be strictly between 0 and 1")
        if mask_group_size < 1 or decoder_depth < 1:
            raise ValueError("mask_group_size and decoder_depth must be positive")
        if self.config.image_size % (self.config.patch_size * 8):
            raise ValueError("Image size must be divisible by the four-stage encoder stride")
        self.grid = self.config.image_size // self.config.patch_size
        if self.grid % mask_group_size or (self.grid // mask_group_size) ** 2 < 2:
            raise ValueError("Mask groups must tile the patch grid, with at least two groups")
        self.mask_ratio, self.mask_group_size = mask_ratio, mask_group_size
        self.norm_pix_loss, self.decoder_depth = norm_pix_loss, decoder_depth
        self.target_z = validate_target_z(target_z, self.config.num_channels)
        self.backbone = VideoSwinBackbone(self.config)
        self.mask_token = nn.Parameter(torch.zeros(self.config.embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder = ReconstructionDecoder(decoder_config(self.config), depth=decoder_depth)

    def set_gradient_checkpointing(self, enabled):
        self.backbone.gradient_checkpointing = enabled
        self.decoder.gradient_checkpointing = enabled

    def training_config(self):
        return {
            "image_size": self.config.image_size, "mask_ratio": self.mask_ratio,
            "mask_group_size": self.mask_group_size, "norm_pix_loss": self.norm_pix_loss,
            "decoder_depth": self.decoder_depth, "target_z": list(self.target_z),
            "window_size": list(self.config.window_size), "drop_path_rate": self.config.drop_path_rate,
        }

    def as_clips(self, images):
        clips = self.backbone.as_clips(images)
        if tuple(clips.shape[-2:]) != (self.config.image_size,) * 2:
            raise ValueError(f"Expected {self.config.image_size}x{self.config.image_size} frames, got {tuple(clips.shape)}")
        return clips

    def make_mask(self, batch_size, device, generator=None):
        """[B, h*w] boolean, True = hidden. There is no time axis: all frames share it."""
        coarse = self.grid // self.mask_group_size
        count = coarse ** 2
        num_masked = min(count - 1, max(1, round(count * self.mask_ratio)))
        order = torch.rand(batch_size, count, device=device, generator=generator).argsort(dim=1)
        mask = torch.zeros(batch_size, count, device=device, dtype=torch.bool)
        mask.scatter_(1, order[:, :num_masked], True)
        return mask.reshape(batch_size, coarse, coarse).repeat_interleave(
            self.mask_group_size, dim=1).repeat_interleave(self.mask_group_size, dim=2).flatten(1)

    def patchify(self, frames):
        """[N, Z, H, W] -> [N, h*w, patch*patch*Z]."""
        patch, grid = self.config.patch_size, self.grid
        count, channels = frames.shape[:2]
        x = frames.reshape(count, channels, grid, patch, grid, patch)
        return x.permute(0, 2, 4, 3, 5, 1).reshape(count, grid * grid, patch * patch * channels)

    def unpatchify(self, patches):
        """Inverse of patchify: [N, h*w, patch*patch*Z] -> [N, Z, H, W]."""
        patch, grid, channels = self.config.patch_size, self.grid, self.config.num_channels
        if patches.ndim != 3 or tuple(patches.shape[1:]) != (grid * grid, patch * patch * channels):
            raise ValueError("Invalid reconstruction patch shape")
        x = patches.reshape(-1, grid, grid, patch, patch, channels)
        return x.permute(0, 5, 1, 3, 2, 4).reshape(-1, channels, grid * patch, grid * patch)

    def _check_mask(self, clips, mask):
        expected = (clips.shape[0], self.grid ** 2)
        if mask.dtype != torch.bool or tuple(mask.shape) != expected:
            raise ValueError(f"Expected boolean patch mask {expected}, got {mask.dtype} {tuple(mask.shape)}")

    def forward_encoder(self, images, mask):
        clips = self.as_clips(images)
        self._check_mask(clips, mask)
        tokens = self.backbone.embed(clips)
        hidden = mask.reshape(clips.shape[0], 1, self.grid, self.grid, 1)
        tokens = torch.where(hidden, self.mask_token.to(tokens.dtype), tokens)
        return self.backbone.encode(tokens)

    def frame_losses(self, images, prediction, mask):
        """[B, T] masked MSE per frame, to see which time points reconstruct poorly."""
        clips = self.as_clips(images)
        self._check_mask(clips, mask)
        if not mask.any(dim=1).all():
            raise ValueError("At least one patch must be masked in every clip")
        batch, time = clips.shape[:2]
        target = self.patchify(clips.flatten(0, 1)).float()
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target shapes must agree")
        # patchify orders values as [pixel_in_patch, Z], not contiguous Z blocks.
        shape = (*target.shape[:2], self.config.patch_size ** 2, self.config.num_channels)
        target = target.reshape(shape)[..., list(self.target_z)].flatten(-2)
        prediction = prediction.float().reshape(shape)[..., list(self.target_z)].flatten(-2)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            variance = target.var(dim=-1, keepdim=True, unbiased=False)
            target = (target - mean) / (variance + 1e-6).sqrt()
        error = (prediction - target).square().mean(dim=-1).reshape(batch, time, -1)
        return (error * mask.unsqueeze(1)).sum(-1) / mask.sum(-1, keepdim=True)

    def forward_loss(self, images, prediction, mask):
        # Every clip hides the same number of patches, so this equals the mean over
        # all hidden pixels of the merged [B*T, Z, H, W] tensor.
        return self.frame_losses(images, prediction, mask).mean()

    def forward(self, images, mask=None):
        clips = self.as_clips(images)
        if mask is None:
            mask = self.make_mask(clips.shape[0], clips.device)
        prediction = self.decoder(self.forward_encoder(clips, mask))
        return self.forward_loss(clips, prediction, mask), prediction, mask

    def metric_inputs(self, images, prediction, mask):
        """Merge B*T so the shared image metrics score each frame separately."""
        clips = self.as_clips(images)
        return clips.flatten(0, 1), self.unpatchify(prediction), mask.repeat_interleave(clips.shape[1], dim=0)

    @torch.no_grad()
    def reconstruct(self, images, mask):
        """Return raw predictions and prediction-in-hidden-areas composites, both [B, T, Z, H, W]."""
        clips = self.as_clips(images)
        _, prediction, _ = self(clips, mask)
        prediction = self.unpatchify(prediction).float().reshape(clips.shape)
        patch = self.config.patch_size
        hidden = mask.reshape(-1, 1, 1, self.grid, self.grid)
        hidden = hidden.repeat_interleave(patch, -2).repeat_interleave(patch, -1)
        return prediction, torch.where(hidden, prediction, clips.float())


def checkpoint_model_config(saved, num_channels=11):
    result = dict(saved)
    result["target_z"] = list(validate_target_z(result["target_z"], num_channels))
    return result
