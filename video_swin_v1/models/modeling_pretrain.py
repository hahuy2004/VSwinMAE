# --------------------------------------------------------
# Based on BEiT, timm, DINO and DeiT code bases
# https://github.com/microsoft/unilm/tree/master/beit
# https://github.com/rwightman/pytorch-image-models/tree/master/timm
# https://github.com/facebookresearch/deit
# https://github.com/facebookresearch/dino
# --------------------------------------------------------'
# Nguồn: references/VideoMAEv2/models/modeling_pretrain.py (VideoMAE V2, MIT License)
#   - PretrainVisionTransformerDecoder: giữ nguyên, chỉ đổi 3 kênh -> 11 slice Z.
#   - PretrainVideoSwinTransformer.forward: giữ nguyên của PretrainVisionTransformer.
#   - AI01: encoder ViT được thay bằng Video Swin (PretrainVideoSwinTransformerEncoder).
from functools import partial

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from einops import rearrange

from .modeling_finetune import Block, get_sinusoid_encoding_table
from .swin_transformer import SwinTransformer3D

# AI01: timm mới chuyển `timm.models.layers` thành `timm.layers`.
try:
    from timm.layers import trunc_normal_ as __call_trunc_normal_
except ImportError:
    from timm.models.layers import trunc_normal_ as __call_trunc_normal_


def trunc_normal_(tensor, mean=0., std=1.):
    __call_trunc_normal_(tensor, mean=mean, std=std, a=-std, b=std)


class PretrainVideoSwinTransformerEncoder(SwinTransformer3D):
    """ AI01: thay cho PretrainVisionTransformerEncoder của VideoMAE.

    ViT của VideoMAE bỏ hẳn token bị che (x[~mask]) trước khi vào encoder. Video Swin chia
    cửa sổ 3D nên cần lưới token đầy đủ, vì vậy:
      1. token bị che được thay bằng mask_token ngay sau patch_embed;
      2. chạy cả 4 stage của Video Swin như bình thường;
      3. chỉ trả về token NHÌN THẤY, đúng như encoder của VideoMAE.

    Một ô mask bằng đúng một token của stage 4 (tubelet x 32 x 32 pixel), nên ô nhìn thấy
    và ô bị che không bao giờ bị PatchMerging trộn vào cùng một token.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mask_stride = 2 ** (self.num_layers - 1)  # 8 token stage 1 = 1 token stage 4
        self.mask_token = nn.Parameter(torch.zeros(1, self.embed_dim, 1, 1, 1))
        trunc_normal_(self.mask_token, std=.02)

    def forward(self, x, mask):
        """ x: [B, T, 11, H, W] như đầu vào của AI01; mask: [B, N], True = bị che, N = số token của stage 4. """
        x = self.patch_embed(rearrange(x, 'b t c h w -> b c t h w'))  # [B, C, D, H/4, W/4]
        B, _, D, H, W = x.shape

        s = self.mask_stride
        w = mask.reshape(B, 1, D, H // s, W // s)
        w = w.repeat_interleave(s, dim=3).repeat_interleave(s, dim=4)
        x = torch.where(w, self.mask_token.type_as(x), x)

        x = self.pos_drop(x)
        for layer in self.layers:
            _, x = layer(x.contiguous())

        x = rearrange(x, 'n c d h w -> n (d h w) c')
        x = self.norm(x)
        x_vis = x[~mask].reshape(B, -1, x.shape[-1])  # ~mask means visible
        return x_vis


class PretrainVisionTransformerDecoder(nn.Module):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    """

    def __init__(self,
                 patch_size=16,
                 num_classes=768,
                 embed_dim=768,
                 depth=12,
                 num_heads=12,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 norm_layer=nn.LayerNorm,
                 init_values=0.,
                 num_patches=196,
                 tubelet_size=2,
                 with_cp=False,
                 in_chans=11):
        super().__init__()
        self.num_classes = num_classes
        # AI01: 11 slice Z thay cho 3 kênh RGB
        assert num_classes == in_chans * tubelet_size * patch_size**2
        # num_features for consistency with other models
        self.num_features = self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.with_cp = with_cp

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)
               ]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                init_values=init_values) for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        self.head = nn.Linear(
            embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(
            self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward(self, x, return_token_num):
        for blk in self.blocks:
            if self.with_cp:
                x = cp.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        if return_token_num > 0:
            # only return the mask tokens predict pixels
            x = self.head(self.norm(x[:, -return_token_num:]))
        else:
            # [B, N, 11 * 2 * 32^2]
            x = self.head(self.norm(x))
        return x


class PretrainVideoSwinTransformer(nn.Module):
    """ Video Swin encoder + VideoMAE decoder. """

    def __init__(
        self,
        img_size=256,
        patch_size=4,
        encoder_in_chans=11,
        encoder_embed_dim=96,
        encoder_depths=(2, 2, 6, 2),
        encoder_num_heads=(3, 6, 12, 24),
        window_size=(8, 7, 7),
        decoder_embed_dim=384,
        decoder_depth=4,
        decoder_num_heads=6,
        mlp_ratio=4.,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.,
        norm_layer=nn.LayerNorm,
        init_values=0.,
        tubelet_size=2,
        with_cp=False,
        all_frames=32,
    ):
        super().__init__()
        self.encoder = PretrainVideoSwinTransformerEncoder(
            patch_size=(tubelet_size, patch_size, patch_size),
            in_chans=encoder_in_chans,
            embed_dim=encoder_embed_dim,
            depths=list(encoder_depths),
            num_heads=list(encoder_num_heads),
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            use_checkpoint=with_cp)

        # AI01: 1 token của stage 4 phủ mask_patch_size x mask_patch_size pixel (4 * 8 = 32)
        self.tubelet_size = tubelet_size
        self.mask_patch_size = patch_size * self.encoder.mask_stride
        assert img_size % self.mask_patch_size == 0, 'img_size phải chia hết cho 32'
        assert all_frames % tubelet_size == 0, 'num_frames phải chia hết cho tubelet_size'
        num_patches = (all_frames // tubelet_size) * (img_size // self.mask_patch_size)**2

        self.decoder = PretrainVisionTransformerDecoder(
            patch_size=self.mask_patch_size,
            num_patches=num_patches,
            num_classes=encoder_in_chans * tubelet_size * self.mask_patch_size**2,
            embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            norm_layer=norm_layer,
            init_values=init_values,
            tubelet_size=tubelet_size,
            with_cp=with_cp,
            in_chans=encoder_in_chans)

        self.encoder_to_decoder = nn.Linear(
            self.encoder.num_features, decoder_embed_dim, bias=False)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.pos_embed = get_sinusoid_encoding_table(num_patches,
                                                     decoder_embed_dim)

        trunc_normal_(self.mask_token, std=.02)

    @torch.jit.ignore
    def no_weight_decay(self):
        # AI01: Video Swin cũng không áp weight decay cho relative_position_bias_table
        # (decay_mult=0. trong config của repo gốc).
        skip = {
            name for name, _ in self.named_parameters()
            if 'relative_position_bias_table' in name
        }
        return skip | {'mask_token', 'encoder.mask_token'}

    def forward(self, x, mask, decode_mask=None):
        decode_vis = mask if decode_mask is None else ~decode_mask

        x_vis = self.encoder(x, mask)  # [B, N_vis, C_e]
        x_vis = self.encoder_to_decoder(x_vis)  # [B, N_vis, C_d]
        B, N_vis, C = x_vis.shape

        # we don't unshuffle the correct visible token order,
        # but shuffle the pos embedding accorddingly.
        expand_pos_embed = self.pos_embed.expand(B, -1, -1).type_as(x).to(
            x.device).clone().detach()
        pos_emd_vis = expand_pos_embed[~mask].reshape(B, -1, C)
        pos_emd_mask = expand_pos_embed[decode_vis].reshape(B, -1, C)

        # [B, N, C_d]
        x_full = torch.cat(
            [x_vis + pos_emd_vis, self.mask_token + pos_emd_mask], dim=1)
        # NOTE: if N_mask==0, the shape of x is [B, N_mask, 11 * 2 * 32 * 32]
        x = self.decoder(x_full, pos_emd_mask.shape[1])

        return x


def pretrain_videoswinmae_tiny_patch244_window877(**kwargs):
    """ Encoder: Video Swin-T, patch (2,4,4), window (8,7,7).
    Decoder: 4 block, rộng 384 = 1/2 encoder (768), như pretrain_videomae_base. """
    return PretrainVideoSwinTransformer(
        encoder_embed_dim=96,
        encoder_depths=(2, 2, 6, 2),
        encoder_num_heads=(3, 6, 12, 24),
        window_size=(8, 7, 7),
        decoder_embed_dim=384,
        decoder_num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs)
