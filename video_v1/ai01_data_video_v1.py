"""Ordered timelapse clips from the same unlabelled .npy manifests as V1/V2.

One parent directory is one well; file names (e.g. 0021441.npy) sort by time.
Training: random clip per well, imitating AI01 v4 (drop frames, then take up to
clip_len consecutive remaining frames). Validation: every frame exactly once.
"""

import math
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader, Dataset

from utils.ai01_data import (
    DEFAULT_PREPROCESSING, ensure_disjoint_wells, load_zstack, read_manifest, resolve_and_check_files,
)
from utils.ai01_train import seed_worker


# AI01 v4: drop_frame_prob = [0.33] * 60 + [0.1] * 60, by position in the well.
EARLY_FRAMES, EARLY_DROP, LATE_DROP = 60, 0.33, 0.1


def group_wells(files):
    """Sorted files -> list of wells, each a time-ordered list of frames."""
    wells = {}
    for file in files:
        wells.setdefault(file.parent, []).append(file)
    return [sorted(frames, key=lambda file: file.name) for _, frames in sorted(wells.items())]


def drop_frames(frames):
    kept = [frame for index, frame in enumerate(frames)
            if random.random() >= (EARLY_DROP if index < EARLY_FRAMES else LATE_DROP)]
    return kept or frames


def random_clip(frames, clip_len, frame_drop=True):
    """Up to clip_len ordered frames; short wells simply give a shorter clip."""
    if frame_drop:
        frames = drop_frames(frames)
    start = random.randint(0, max(0, len(frames) - clip_len))
    return frames[start:start + clip_len]


def split_clips(frames, clip_len):
    """Contiguous, nearly equal clips covering each frame once: 69 -> 23+23+23."""
    count = math.ceil(len(frames) / clip_len)
    edges = [round(index * len(frames) / count) for index in range(count + 1)]
    return [frames[start:stop] for start, stop in zip(edges, edges[1:])]


class _ClipDataset(Dataset):
    augment = False

    def __init__(self, data_path=None, manifest=None, preprocessing=None, array_layout="auto", clip_len=32):
        if (data_path is None) == (manifest is None):
            raise ValueError("Provide exactly one of data_path or manifest")
        if clip_len < 1:
            raise ValueError("clip_len must be positive")
        if manifest is not None:
            files = read_manifest(manifest)
        else:
            if not Path(data_path).is_dir():
                raise ValueError(f"Not a data directory: {data_path}")
            files = list(Path(data_path).rglob("*.npy"))
        if not files:
            raise ValueError("No .npy images found")
        self.wells = group_wells(resolve_and_check_files(files))
        self.preprocessing = dict(DEFAULT_PREPROCESSING if preprocessing is None else preprocessing)
        self.array_layout, self.clip_len = array_layout, clip_len

    def load(self, frames):
        return torch.stack([load_zstack(file, self.preprocessing, self.array_layout) for file in frames])


class AI01ClipTrainDataset(_ClipDataset):
    """clips_per_well random clips from each well per epoch, so wells weigh equally."""

    def __init__(self, *args, clips_per_well=4, frame_drop=True, augment=True, **kwargs):
        super().__init__(*args, **kwargs)
        if clips_per_well < 1:
            raise ValueError("clips_per_well must be positive")
        self.clips_per_well, self.frame_drop, self.augment = clips_per_well, frame_drop, augment
        self.files = [file for well in self.wells for file in well]

    def __len__(self):
        return len(self.wells) * self.clips_per_well

    def __getitem__(self, index):
        clip = self.load(random_clip(self.wells[index % len(self.wells)], self.clip_len, self.frame_drop))
        # One transform for the whole clip: never augment frames or Z independently.
        if self.augment:
            if random.random() < 0.5:
                clip = clip.flip(-1)
            if random.random() < 0.5:
                clip = clip.flip(-2)
            clip = torch.rot90(clip, random.randrange(4), (-2, -1))
        return clip.contiguous()


class AI01ClipValidationDataset(_ClipDataset):
    """Deterministic clips. `files` lists frames in the exact order clips yield them."""

    def __init__(self, *args, max_clips=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.clips = [clip for well in self.wells for clip in split_clips(well, self.clip_len)]
        self.num_frames = sum(map(len, self.clips))
        if max_clips:
            self.clips = self.clips[:max_clips]
        self.files = [file for clip in self.clips for file in clip]

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        return self.load(self.clips[index])


def require_single_clip_batches(args):
    if args.batch_size != 1:
        raise ValueError("Clips have different lengths, so video_v1 needs --batch_size 1; use --accum_iter instead")


def build_clip_data(args, preprocessing, generator, device, logger):
    """Video replacement for utils.ai01_train.build_image_data."""
    require_single_clip_batches(args)
    if args.sampling != "well":
        raise ValueError("video_v1 always samples clips equally per well")
    dataset = AI01ClipTrainDataset(
        data_path=args.data_path, manifest=args.manifest, preprocessing=preprocessing,
        array_layout=args.array_layout, clip_len=args.clip_len, clips_per_well=args.clips_per_well,
        frame_drop=not args.no_frame_drop, augment=not args.no_augment,
    )
    lengths = [len(well) for well in dataset.wells]
    logger.info("Train wells=%s frames=%s (per well min=%s max=%s), clips/epoch=%s, first clip=%s",
                len(lengths), sum(lengths), min(lengths), max(lengths), len(dataset), tuple(dataset[0].shape))
    loader = DataLoader(
        dataset, batch_size=1, shuffle=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", generator=generator, worker_init_fn=seed_worker,
    )
    if not args.val_manifest:
        return dataset, loader, None, None
    validation = AI01ClipValidationDataset(
        manifest=args.val_manifest, preprocessing=preprocessing,
        array_layout=args.array_layout, clip_len=args.clip_len,
    )
    ensure_disjoint_wells(dataset, validation)
    logger.info("Validation wells=%s frames=%s clips=%s", len(validation.wells), len(validation.files), len(validation))
    return dataset, loader, validation, DataLoader(validation, batch_size=1, shuffle=False)
