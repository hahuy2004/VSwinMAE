# Nguồn: references/VideoMAEv2/dataset/build.py (MIT License)
# AI01: dataset đọc mapping file hoặc train.txt/val.txt; thêm tập validation.
from .pretrain_datasets import (  # noqa: F401
    DataAugmentationForVideoSwinMAE, TimelapseVideoMAE,
)


def build_pretraining_dataset(args):
    transform = DataAugmentationForVideoSwinMAE(args, train=True)
    dataset = TimelapseVideoMAE(
        root=args.data_root,
        setting=args.data_path,
        train=True,
        split_file=args.split_file,
        split_key='train_wells',
        path_replace=args.path_replace,
        new_length=args.num_frames,
        new_step=args.sampling_rate,
        drop_frame_prob=args.drop_frame_prob,
        transform=transform,
        num_sample=args.num_sample)
    print("Data Aug = %s" % str(transform))
    return dataset


def build_validation_dataset(args):
    """ Trả None nếu không khai báo --val_data_path và --split_file. """
    if not args.val_data_path and not args.split_file:
        return None
    return TimelapseVideoMAE(
        root=args.data_root,
        setting=args.val_data_path or args.data_path,
        train=False,
        split_file=args.split_file,
        split_key='val_wells',
        path_replace=args.path_replace,
        new_length=args.num_frames,
        new_step=args.sampling_rate,
        transform=DataAugmentationForVideoSwinMAE(args, train=False))
