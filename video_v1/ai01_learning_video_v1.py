"""Optimizer groups, per-stage monitoring and single-frame views for diagnostics."""

from types import SimpleNamespace

from utils.ai01_learning import StageLearningMonitor as BaseStageLearningMonitor
from .ai01_backbone_video_v1 import STAGE_NAMES


def stage_parameters(backbone):
    groups = {}
    for index, name in enumerate(STAGE_NAMES):
        parameters = list(backbone.stages[index].parameters()) + list(backbone.output_norms[name].parameters())
        if index < 3:
            parameters += list(backbone.downsamples[index].parameters())
        if index == 0:
            parameters += list(backbone.patch_embed.parameters()) + list(backbone.patch_norm.parameters())
        groups[name] = parameters
    return groups


class VideoStageLearningMonitor(BaseStageLearningMonitor):
    def __init__(self, backbone, output, logger, log_freq=20):
        super().__init__(stage_parameters(backbone), output, logger, log_freq)


def optimizer_parameter_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        plain = parameter.ndim <= 1 or name.endswith("relative_position_bias_table")
        (no_decay if plain else decay).append(parameter)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def _middle(features):
    """Keep the middle frame of one clip: [T, C, h, w] -> [1, C, h, w]."""
    middle = features[0].shape[0] // 2
    return tuple(feature[middle:middle + 1] for feature in features)


class _MiddleFrameBackbone:
    def __init__(self, backbone):
        self.backbone = backbone

    def modules(self):
        return self.backbone.modules()

    def __call__(self, images):
        return SimpleNamespace(feature_maps=_middle(self.backbone(images).feature_maps))


class _MiddleFrameModel:
    """The encoder still sees the whole clip; only the logged map is one frame."""

    def __init__(self, model):
        self.model, self.backbone = model, _MiddleFrameBackbone(model.backbone)
        self.make_mask, self.eval, self.train = model.make_mask, model.eval, model.train

    @property
    def training(self):
        return self.model.training

    def forward_encoder(self, images, mask):
        return _middle(self.model.forward_encoder(images, mask))


class _MiddleFrameDataset:
    augment = False

    def __init__(self, dataset):
        self.dataset = dataset
        self.files = [clip[len(clip) // 2] for clip in dataset.clips]

    def __getitem__(self, index):
        return self.dataset[index]


def middle_frame_view(model, dataset):
    """Adapt clips to the shared FeatureLogger, which expects one image per sample."""
    return _MiddleFrameModel(model), _MiddleFrameDataset(dataset)
