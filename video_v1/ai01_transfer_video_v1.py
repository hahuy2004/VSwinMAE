"""Export the SSL encoder and put it into the AI01 v4 Mask2Former.

    backbone = load_exported_backbone("encoder-last.pt", image_processor=image_processor)
    attach_backbone(hf_model, backbone)

Everything after the backbone keeps receiving four [B*T, C, h, w] maps.
"""

from dataclasses import replace
from pathlib import Path

import torch

from utils.ai01_data import DEFAULT_PREPROCESSING
from utils.ai01_preprocessing import validate_preprocessing
from .ai01_backbone_video_v1 import VideoSwinBackbone, VideoSwinConfig


FORMAT = "ai01-video-swin-backbone-v1"
# These do not change any weight, so SSL and fine-tuning may use different values.
RUNTIME_FIELDS = ("image_size", "drop_path_rate")


def export_encoder(backbone, path, preprocessing=None):
    if not isinstance(backbone, VideoSwinBackbone):
        raise TypeError("Export requires a VideoSwinBackbone")
    spec = dict(DEFAULT_PREPROCESSING if preprocessing is None else preprocessing)
    if backbone.config.num_channels != spec["num_channels"]:
        raise ValueError("Encoder/preprocessing channel counts disagree")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "format": FORMAT, "backbone_config": backbone.config.to_dict(), "preprocessing": spec,
        "encoder": {key: value.detach().cpu().clone() for key, value in backbone.state_dict().items()},
    }, temporary)
    temporary.replace(path)


def _read_export(path):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("format") != FORMAT:
        raise ValueError("Not a video_v1 encoder export; 2D v1/v2 exports and full SSL checkpoints cannot be used")
    return artifact


def load_ai01_encoder(backbone, path, image_processor=None):
    """Strictly load an export into an existing VideoSwinBackbone."""
    if not isinstance(backbone, VideoSwinBackbone):
        raise TypeError("Target must be a VideoSwinBackbone; a 2D Swin cannot hold 3D window weights")
    artifact = _read_export(path)
    source, target = artifact["backbone_config"], backbone.config.to_dict()
    for field, value in target.items():
        if field not in RUNTIME_FIELDS and source.get(field) != value:
            raise ValueError(f"Backbone mismatch for {field}: SSL={source.get(field)}, target={value}")
    validate_preprocessing(artifact["preprocessing"], image_processor)
    backbone.load_state_dict(artifact["encoder"], strict=True)
    return {"loaded_tensors": len(artifact["encoder"]), "preprocessing": artifact["preprocessing"]}


def load_exported_backbone(path, image_processor=None, drop_path_rate=0.0, gradient_checkpointing=False):
    """Build a backbone from an export. Pass v4's image_processor to verify mean/std."""
    config = replace(VideoSwinConfig.from_dict(_read_export(path)["backbone_config"]), drop_path_rate=drop_path_rate)
    backbone = VideoSwinBackbone(config, gradient_checkpointing=gradient_checkpointing)
    load_ai01_encoder(backbone, path, image_processor)
    return backbone


def attach_backbone(model, backbone):
    """Replace Mask2Former's encoder in place. Call BEFORE creating the optimizer/Trainer.

    A freshly built VideoSwinBackbone() gives the "3D without SSL" baseline.
    v4 passes [T, 11, H, W] with batch 1, which is read as one clip. Any batch with
    more than one clip must reach the backbone as [B, T, 11, H, W].
    """
    module = model.model.pixel_level_module
    expected = getattr(module.encoder, "channels", None)
    if expected is not None and list(expected) != list(backbone.channels):
        raise ValueError(f"Pixel decoder expects channels {list(expected)}, backbone gives {backbone.channels}")
    module.encoder = backbone
    return model
