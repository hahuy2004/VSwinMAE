# AI01: file viết mới. Đưa encoder đã pretrain vào Mask2Former của notebook v4.
"""
    from video_swin_v1.models.ai01_backbone import attach_backbone, build_backbone

    backbone = build_backbone('checkpoint-799.pth')
    attach_backbone(hf_model, backbone)   # gọi TRƯỚC khi tạo optimizer/Trainer

Vào/ra giống hệt Swin 2D mà v4 đang dùng:
    vào : pixel_values [T, 11, 256, 256], T frame liên tiếp của MỘT well
    ra  : BackboneOutput.feature_maps = 4 tensor
          [T, 96, 64, 64], [T, 192, 32, 32], [T, 384, 16, 16], [T, 768, 8, 8]
Khác ở bên trong: các frame trao đổi thông tin với nhau qua attention 3D.
"""
import torch
import torch.nn as nn
from einops import rearrange
from transformers.modeling_outputs import BackboneOutput

from .swin_transformer import SwinTransformer3D


class VideoSwinBackbone(nn.Module):

    def __init__(self, tubelet_size=2, in_chans=11, drop_path_rate=0.1,
                 use_checkpoint=False):
        super().__init__()
        self.tubelet_size = tubelet_size
        self.encoder = SwinTransformer3D(
            patch_size=(tubelet_size, 4, 4),
            in_chans=in_chans,
            drop_path_rate=drop_path_rate,
            use_checkpoint=use_checkpoint)
        self.encoder.norm = nn.Identity()  # thay bằng self.norms[3]
        # Mask2Former đọc thuộc tính này
        self.channels = [self.encoder.embed_dim * 2**i for i in range(4)]

        # Token 2x4x4 gộp 2 frame thành 1 mốc. Mask2Former cần feature cho từng frame,
        # nên mỗi stage có một lớp đưa T/2 mốc về T mốc. Khởi tạo: hai frame trong cặp
        # nhận cùng feature của token, sau đó fine-tune sẽ học cách tách chúng ra.
        self.temporal_upsamples = nn.ModuleList()
        for dim in self.channels:
            if tubelet_size == 1:
                self.temporal_upsamples.append(nn.Identity())
                continue
            kernel = (tubelet_size, 1, 1)
            layer = nn.ConvTranspose3d(dim, dim, kernel, stride=kernel)
            with torch.no_grad():
                layer.weight.copy_(
                    torch.eye(dim)[:, :, None, None, None].expand_as(
                        layer.weight))
                layer.bias.zero_()
            self.temporal_upsamples.append(layer)
        # Mỗi stage một LayerNorm trước khi ra ngoài, như SwinBackbone của transformers
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for dim in self.channels)

    def forward(self, pixel_values, *args, **kwargs):
        x = pixel_values
        if x.ndim == 4:  # v4: [T, 11, H, W] là một clip
            x = x.unsqueeze(0)
        T = x.shape[1]
        x = rearrange(x, 'b t c h w -> b c t h w')

        feature_maps = []
        # T lẻ: PatchEmbed3D tự đệm thêm frame, và [:, :, :T] cắt phần đệm đó đi
        for feat, upsample, norm in zip(
                self.encoder.forward_features(x), self.temporal_upsamples,
                self.norms):
            feat = upsample(feat)[:, :, :T]
            feat = norm(rearrange(feat, 'b c t h w -> (b t) h w c'))
            feature_maps.append(
                rearrange(feat, 'bt h w c -> bt c h w').contiguous())
        return BackboneOutput(feature_maps=tuple(feature_maps))


def build_backbone(checkpoint_path='', tubelet_size=2, **kwargs):
    """ Tạo backbone; nếu có checkpoint-*.pth thì nạp encoder đã pretrain. """
    if not checkpoint_path:
        return VideoSwinBackbone(tubelet_size=tubelet_size, **kwargs)

    checkpoint = torch.load(
        checkpoint_path, map_location='cpu', weights_only=True)
    backbone = VideoSwinBackbone(
        tubelet_size=checkpoint['args']['tubelet_size'], **kwargs)
    state_dict = {}
    for key, value in checkpoint['model'].items():
        if not key.startswith('encoder.') or key == 'encoder.mask_token':
            continue  # bỏ decoder và mask_token, chỉ dùng khi pretrain
        if key.startswith('encoder.norm.'):
            key = key.replace('encoder.norm.', 'norms.3.')
        state_dict[key] = value
    msg = backbone.load_state_dict(state_dict, strict=False)
    # Chỉ được thiếu các lớp mới của fine-tune
    new_layers = ('temporal_upsamples.', 'norms.0.', 'norms.1.', 'norms.2.')
    wrong = [k for k in msg.missing_keys if not k.startswith(new_layers)]
    if wrong or msg.unexpected_keys:
        raise RuntimeError('Checkpoint không khớp backbone: thiếu %s, thừa %s' %
                           (wrong, msg.unexpected_keys))
    print('Loaded %d tensors from %s' % (len(state_dict), checkpoint_path))
    return backbone


def attach_backbone(hf_model, backbone):
    """ Thay encoder của Mask2FormerForUniversalSegmentation. """
    module = hf_model.model.pixel_level_module
    old_channels = getattr(module.encoder, 'channels', None)
    if old_channels is not None and list(old_channels) != backbone.channels:
        raise ValueError('Mask2Former cần %s kênh, backbone trả %s' %
                         (list(old_channels), backbone.channels))
    module.encoder = backbone
    return hf_model
