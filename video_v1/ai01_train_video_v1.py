"""Train AI01 Video Swin V1 Tiny MAE. Run: python -m video_v1.ai01_train_video_v1 ..."""

import logging
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

from utils.ai01_train import main as train_main, parser as train_parser
from .ai01_data_video_v1 import build_clip_data, require_single_clip_batches
from .ai01_learning_video_v1 import VideoStageLearningMonitor, middle_frame_view, optimizer_parameter_groups
from .ai01_model_video_v1 import (
    AI01VideoSwinMAE, DEFAULT_VIDEO_TARGET_Z, TRAINING_FORMAT, checkpoint_model_config,
)
from .ai01_transfer_video_v1 import export_encoder, load_ai01_encoder


def parser():
    result = train_parser()
    result.description = __doc__
    result.set_defaults(output_dir="output_ai01_video_v1_ssl", batch_size=1, accum_iter=4,
                        mask_group_size=8, target_z=list(DEFAULT_VIDEO_TARGET_Z))
    result.add_argument("--clip_len", type=int, default=32, help="Maximum frames T per clip")
    result.add_argument("--clips_per_well", type=int, default=4, help="Random clips from each well per epoch")
    result.add_argument("--no_frame_drop", action="store_true",
                        help="Use strictly consecutive frames instead of imitating AI01 v4's random frame dropping")
    result.add_argument("--window_size", type=int, nargs=3, default=[8, 8, 8], metavar=("T", "H", "W"))
    result.add_argument("--drop_path_rate", type=float, default=0.0)
    result.add_argument("--gradient_checkpointing", action="store_true",
                        help="Recompute blocks during backward: less GPU memory, slower")
    return result


def main(args):
    require_single_clip_batches(args)
    output = Path(args.output_dir)
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new empty output_dir or --resume; never overwrite another SSL run")

    def factory(**settings):
        model = AI01VideoSwinMAE(window_size=args.window_size, drop_path_rate=args.drop_path_rate, **settings)
        model.set_gradient_checkpointing(args.gradient_checkpointing)
        return model

    return train_main(
        args, model_factory=factory, encoder_exporter=export_encoder,
        encoder_loader=load_ai01_encoder, training_format=TRAINING_FORMAT,
        saved_config_reader=checkpoint_model_config, monitor_factory=VideoStageLearningMonitor,
        parameter_groups=optimizer_parameter_groups, data_builder=build_clip_data,
        feature_view=middle_frame_view,
        extra_resume_settings=("clip_len", "clips_per_well", "no_frame_drop"),
    )


if __name__ == "__main__":
    try:
        main(parser().parse_args())
    except Exception:
        logging.getLogger("ai01_ssl").exception("Video Swin V1 MAE training failed")
        raise
