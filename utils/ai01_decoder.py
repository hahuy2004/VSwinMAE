"""Swin V1 reconstruction decoder shared by image (v1) and video (video_v1) MAE.

It receives the four [N, C, H, W] backbone maps and treats every N independently.
For video, N = B*T, so only the encoder can exchange information across frames.
"""

from functools import partial
import math

from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.swin.modeling_swin import SwinStage

from .ai01_layers import PatchExpansion


def _run_stage(stage, dimensions, tokens):
    # HF handles padding for 64x64/window7, unlike the original RGB decoder.
    return stage(tokens, dimensions, always_partition=True)[0]


class ReconstructionDecoder(nn.Module):
    def __init__(self, config, depth=2):
        super().__init__()
        self.gradient_checkpointing = False
        self.expansions = nn.ModuleList()
        self.stages = nn.ModuleList()
        for index in (2, 1, 0):
            dim = config.embed_dim * 2 ** index
            self.expansions.append(PatchExpansion(2 * dim))
            grid = config.image_size // config.patch_size // 2 ** index
            self.stages.append(SwinStage(
                config, dim=dim, input_resolution=(grid, grid), depth=depth,
                num_heads=config.num_heads[index], drop_path=[0.0] * depth,
                downsample=None,
            ))
        self.norm = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        self.prediction = nn.Linear(config.embed_dim, config.patch_size ** 2 * config.num_channels)

    def forward(self, feature_maps):
        x = feature_maps[-1].permute(0, 2, 3, 1).contiguous()
        for expand, stage, skip in zip(self.expansions, self.stages, reversed(feature_maps[:-1])):
            x = expand(x)
            x = (x + skip.permute(0, 2, 3, 1)) / math.sqrt(2.0)
            batch, height, width, channels = x.shape
            # partial binds this iteration's stage: checkpoint reruns it during backward.
            run = partial(_run_stage, stage, (height, width))
            tokens = x.reshape(batch, height * width, channels)
            if self.gradient_checkpointing and self.training:
                tokens = checkpoint(run, tokens, use_reentrant=False)
            else:
                tokens = run(tokens)
            x = tokens.reshape(batch, height, width, channels)
        return self.prediction(self.norm(x.flatten(1, 2)))
