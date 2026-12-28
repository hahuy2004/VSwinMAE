"""Evaluate video_v1 reconstruction. Run: python -m video_v1.ai01_evaluate_video_v1 ..."""

import os

os.environ.setdefault("USE_TF", "0")

from utils.ai01_evaluate import main as evaluate_main, parser as evaluate_parser
from .ai01_data_video_v1 import AI01ClipValidationDataset, require_single_clip_batches
from .ai01_model_video_v1 import AI01VideoSwinMAE, TRAINING_FORMAT, checkpoint_model_config


def parser():
    result = evaluate_parser()
    result.description = __doc__
    result.set_defaults(batch_size=1)
    result.add_argument("--clip_len", type=int, default=32, help="Keep equal to training; --max_samples counts clips")
    return result


def main(args):
    require_single_clip_batches(args)

    def dataset_factory(args, preprocessing):
        dataset = AI01ClipValidationDataset(
            manifest=args.val_manifest, preprocessing=preprocessing, array_layout=args.array_layout,
            clip_len=args.clip_len, max_clips=args.max_samples,
        )
        return dataset, dataset.num_frames

    return evaluate_main(args, model_factory=AI01VideoSwinMAE, training_format=TRAINING_FORMAT,
                         saved_config_reader=checkpoint_model_config, dataset_factory=dataset_factory)


if __name__ == "__main__":
    main(parser().parse_args())
