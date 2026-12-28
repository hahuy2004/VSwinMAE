"""Video Swin V1 backbone: 3D attention inside, four Mask2Former-ready 2D maps outside.

Input : [B, T, 11, H, W], or [T, 11, H, W] which is read as ONE clip (AI01 v4 batch).
Inside: [B, T, h, w, C] at every stage; T is never downsampled.
Output: BackboneOutput.feature_maps, four [B*T, C, h, w] tensors in frame order,
        the same shapes and attribute that transformers.SwinBackbone returns.
"""

from dataclasses import asdict, dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import BackboneOutput


STAGE_NAMES = ("stage1", "stage2", "stage3", "stage4")


@dataclass(frozen=True)
class VideoSwinConfig:
    """Swin V1 Tiny widths/depths, with an 8x8x8 (time, height, width) window."""

    image_size: int = 256
    patch_size: int = 4  # Spatial only: one token per frame, never merging frames.
    num_channels: int = 11
    embed_dim: int = 96
    depths: tuple = (2, 2, 6, 2)
    num_heads: tuple = (3, 6, 12, 24)
    window_size: tuple = (8, 8, 8)
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    layer_norm_eps: float = 1e-5
    drop_path_rate: float = 0.0

    def __post_init__(self):
        for name in ("depths", "num_heads", "window_size"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if len(self.depths) != 4 or len(self.num_heads) != 4 or len(self.window_size) != 3:
            raise ValueError("Require four stages and a (time, height, width) window")
        if min(self.window_size) < 1 or not 0 <= self.drop_path_rate < 1:
            raise ValueError("Invalid window_size or drop_path_rate")
        if any(self.embed_dim * 2 ** i % heads for i, heads in enumerate(self.num_heads)):
            raise ValueError("Stage channels must be divisible by their attention heads")

    def to_dict(self):
        return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, values):
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown Video Swin settings: {sorted(unknown)}")
        return cls(**values)


def merge_time(x):
    """[B, T, h, w, C] -> [B*T, C, h, w], keeping frame order."""
    return x.flatten(0, 1).permute(0, 3, 1, 2).contiguous()


def window_partition(x, window):
    """[B, T, H, W, C] -> [B*windows, tokens, C]; all windows of clip 0 come first."""
    batch, time, height, width, channels = x.shape
    p, h, w = window
    x = x.reshape(batch, time // p, p, height // h, h, width // w, w, channels)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(-1, p * h * w, channels)


def window_reverse(windows, window, size):
    """Inverse of window_partition for a padded (T, H, W) size."""
    time, height, width = size
    p, h, w = window
    channels = windows.shape[-1]
    x = windows.reshape(-1, time // p, height // h, width // w, p, h, w, channels)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(-1, time, height, width, channels)


def runtime_window(size, window, shifted):
    """Shrink the window to short axes (e.g. T=3) and never shift such an axis."""
    pairs = [(length, 0) if length <= limit else (limit, limit // 2 if shifted else 0)
             for length, limit in zip(size, window)]
    return tuple(pair[0] for pair in pairs), tuple(pair[1] for pair in pairs)


def allowed_pairs(size, padded, window, shift, device):
    """Boolean [windows, tokens, tokens] mask, or None when every pair may attend.

    Blocks pairs that only became neighbours through the cyclic shift, and blocks
    attention TO padding tokens. Coordinates are those after the cyclic shift.
    """
    if not any(shift) and tuple(size) == tuple(padded):
        return None
    regions = torch.zeros((1, *padded, 1), dtype=torch.long, device=device)
    for axis in range(3):
        label = torch.zeros(padded[axis], dtype=torch.long, device=device)
        if shift[axis]:
            label[-window[axis]:-shift[axis]] = 1
            label[-shift[axis]:] = 2
        view = [1, 1, 1, 1, 1]
        view[axis + 1] = padded[axis]
        regions = regions * 3 + label.view(view)
    real = torch.zeros((1, *padded, 1), dtype=torch.bool, device=device)
    real[:, :size[0], :size[1], :size[2]] = True
    real = torch.roll(real, shifts=[-s for s in shift], dims=(1, 2, 3))
    regions = window_partition(regions, window).squeeze(-1)
    real = window_partition(real, window).squeeze(-1)
    return (regions[:, :, None] == regions[:, None, :]) & real[:, None, :]


class DropPath(nn.Module):
    """Stochastic depth per clip."""

    def __init__(self, rate):
        super().__init__()
        self.rate = rate

    def forward(self, x):
        if self.rate == 0 or not self.training:
            return x
        keep = 1 - self.rate
        return x * x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep) / keep


class WindowAttention3D(nn.Module):
    """Swin V1 (pre-norm block, dot product, bias table) attention over T, H and W."""

    def __init__(self, dim, window, num_heads, qkv_bias=True):
        super().__init__()
        self.window, self.num_heads = window, num_heads
        p, h, w = window
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * p - 1) * (2 * h - 1) * (2 * w - 1), num_heads))
        coordinates = torch.stack(torch.meshgrid(
            torch.arange(p), torch.arange(h), torch.arange(w), indexing="ij")).flatten(1)
        relative = coordinates[:, :, None] - coordinates[:, None, :]
        index = ((relative[0] + p - 1) * (2 * h - 1) + relative[1] + h - 1) * (2 * w - 1) + relative[2] + w - 1
        self.register_buffer("relative_position_index", index, persistent=False)

    def position_bias(self, window):
        """[1, heads, tokens, tokens]; smaller windows reuse the same relative offsets."""
        index = self.relative_position_index
        if tuple(window) != tuple(self.window):
            p, h, w = window
            index = index.reshape(*self.window, *self.window)[:p, :h, :w, :p, :h, :w]
        tokens = window[0] * window[1] * window[2]
        bias = self.relative_position_bias_table[index.reshape(-1)]
        return bias.reshape(tokens, tokens, self.num_heads).permute(2, 0, 1).unsqueeze(0)

    def forward(self, windows, window, allowed=None):
        count, tokens, dim = windows.shape
        qkv = self.qkv(windows).reshape(count, tokens, 3, self.num_heads, dim // self.num_heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.position_bias(window)
        if allowed is not None:
            allowed = allowed.repeat(count // allowed.shape[0], 1, 1).unsqueeze(1)
            # -100 as in Swin: finite, so an all-padding window cannot produce NaN.
            bias = torch.where(allowed, bias, bias.new_tensor(-100.0))
        x = F.scaled_dot_product_attention(query, key, value, attn_mask=bias.to(query.dtype))
        return self.proj(x.transpose(1, 2).reshape(count, tokens, dim))


class VideoSwinBlock(nn.Module):
    def __init__(self, config, dim, num_heads, shifted, drop_path):
        super().__init__()
        self.window, self.shifted = config.window_size, shifted
        hidden = int(dim * config.mlp_ratio)
        self.norm1 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.attn = WindowAttention3D(dim, config.window_size, num_heads, config.qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.drop_path = DropPath(drop_path)

    def attention(self, x):
        size = tuple(x.shape[1:4])
        window, shift = runtime_window(size, self.window, self.shifted)
        pad = [-length % limit for length, limit in zip(size, window)]
        padded = tuple(length + extra for length, extra in zip(size, pad))
        x = F.pad(x, (0, 0, 0, pad[2], 0, pad[1], 0, pad[0]))
        if any(shift):
            x = torch.roll(x, shifts=[-s for s in shift], dims=(1, 2, 3))
        allowed = allowed_pairs(size, padded, window, shift, x.device)
        x = window_reverse(self.attn(window_partition(x, window), window, allowed), window, padded)
        if any(shift):
            x = torch.roll(x, shifts=list(shift), dims=(1, 2, 3))
        return x[:, :size[0], :size[1], :size[2]]

    def forward(self, x):
        x = x + self.drop_path(self.attention(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging(nn.Module):
    """Halve H and W, double C, keep every frame."""

    def __init__(self, dim, eps):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim, eps=eps)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        x = torch.cat([x[:, :, 0::2, 0::2], x[:, :, 1::2, 0::2],
                       x[:, :, 0::2, 1::2], x[:, :, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))


class VideoSwinBackbone(nn.Module):
    def __init__(self, config=None, gradient_checkpointing=False):
        super().__init__()
        self.config = config = VideoSwinConfig() if config is None else config
        self.gradient_checkpointing = gradient_checkpointing
        self.channels = [config.embed_dim * 2 ** index for index in range(4)]
        patch = (1, config.patch_size, config.patch_size)
        self.patch_embed = nn.Conv3d(config.num_channels, config.embed_dim, patch, stride=patch)
        self.patch_norm = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        total = sum(config.depths)
        rates = [config.drop_path_rate * index / max(1, total - 1) for index in range(total)]
        self.stages, self.downsamples, start = nn.ModuleList(), nn.ModuleList(), 0
        for index, (dim, depth, heads) in enumerate(zip(self.channels, config.depths, config.num_heads)):
            self.stages.append(nn.ModuleList(
                VideoSwinBlock(config, dim, heads, shifted=block % 2 == 1, drop_path=rates[start + block])
                for block in range(depth)))
            start += depth
            if index < 3:
                self.downsamples.append(PatchMerging(dim, config.layer_norm_eps))
        self.output_norms = nn.ModuleDict({
            name: nn.LayerNorm(dim, eps=config.layer_norm_eps) for name, dim in zip(STAGE_NAMES, self.channels)})
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, WindowAttention3D):
                nn.init.trunc_normal_(module.relative_position_bias_table, std=0.02)

    def as_clips(self, images):
        """Validate input; a 4D [T, Z, H, W] tensor is ONE clip of T ordered frames."""
        if images.ndim == 4:
            images = images.unsqueeze(0)
        if images.ndim != 5 or images.shape[2] != self.config.num_channels or images.shape[1] < 1:
            raise ValueError(f"Expected [B, T, {self.config.num_channels}, H, W] or "
                             f"[T, {self.config.num_channels}, H, W], got {tuple(images.shape)}")
        stride = self.config.patch_size * 8
        if images.shape[-2] % stride or images.shape[-1] % stride:
            raise ValueError(f"Image height and width must be divisible by {stride}")
        return images

    def embed(self, clips):
        """[B, T, Z, H, W] -> [B, T, h, w, C]."""
        x = self.patch_embed(clips.transpose(1, 2))
        return self.patch_norm(x.permute(0, 2, 3, 4, 1))

    def encode(self, x):
        """Token grid [B, T, h, w, C] -> four normalized [B*T, C, h, w] maps."""
        features = []
        for index, (name, blocks) in enumerate(zip(STAGE_NAMES, self.stages)):
            for block in blocks:
                if self.gradient_checkpointing and self.training:
                    x = checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
            features.append(merge_time(self.output_norms[name](x)))
            if index < 3:
                x = self.downsamples[index](x)
        return tuple(features)

    def forward(self, pixel_values):
        return BackboneOutput(feature_maps=self.encode(self.embed(self.as_clips(pixel_values))))
