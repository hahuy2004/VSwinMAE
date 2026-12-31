# Nguồn:
#   - references/VideoMAEv2/dataset/pretrain_datasets.py (MIT License): cấu trúc hai class,
#     _sample_train_indices và get_frame_id_list.
#   - Limit/datasets/dataset.py của AI01: cách đọc mapping file và bỏ ngẫu nhiên frame.
import json
import os
import random

import numpy as np
import torch

from .masking_generator import (
    RunningCellMaskingGenerator,
    TubeMaskingGenerator,
)

# AI01 v4: image_processor lấy trung bình mean/std của 3 kênh ImageNet, dùng chung cho mọi slice Z.
AI01_MEAN = (0.485 + 0.456 + 0.406) / 3
AI01_STD = (0.229 + 0.224 + 0.225) / 3
NUM_Z = 11


class DataAugmentationForVideoSwinMAE(object):

    def __init__(self, args, train=True):
        self.train = train
        if args.mask_type == 'tube':
            self.encoder_mask_map_generator = TubeMaskingGenerator(
                args.window_size, args.mask_ratio)
        else:
            raise NotImplementedError(
                'Unsupported encoder masking strategy type.')
        if args.decoder_mask_ratio > 0.:
            if args.decoder_mask_type == 'run_cell':
                self.decoder_mask_map_generator = RunningCellMaskingGenerator(
                    args.window_size, args.decoder_mask_ratio)
            else:
                raise NotImplementedError(
                    'Unsupported decoder masking strategy type.')

    def __call__(self, images):
        """ images: uint8 [T, Z, H, W] -> float [T, Z, H, W] và hai mask. """
        # AI01: phôi không có chiều cố định nên lật/xoay 90 độ thay cho GroupMultiScaleCrop.
        # Cùng một phép biến đổi cho mọi frame và mọi slice Z.
        if self.train:
            if random.random() < 0.5:
                images = images[..., ::-1]
            if random.random() < 0.5:
                images = images[..., ::-1, :]
            images = np.rot90(images, random.randrange(4), axes=(-2, -1))
        process_data = torch.from_numpy(np.ascontiguousarray(images)).float()
        process_data = (process_data / 255. - AI01_MEAN) / AI01_STD
        # Giữ thứ tự [T, Z, H, W] như đầu vào của AI01; encoder tự đổi trục cho Conv3d.

        encoder_mask_map = self.encoder_mask_map_generator()
        if hasattr(self, 'decoder_mask_map_generator'):
            decoder_mask_map = self.decoder_mask_map_generator()
        else:
            decoder_mask_map = 1 - encoder_mask_map
        return process_data, encoder_mask_map, decoder_mask_map

    def __repr__(self):
        repr = "(DataAugmentationForVideoSwinMAE,\n"
        repr += "  flip/rot90 = %s,\n" % self.train
        repr += "  Encoder Masking Generator = %s,\n" % str(
            self.encoder_mask_map_generator)
        if hasattr(self, 'decoder_mask_map_generator'):
            repr += "  Decoder Masking Generator = %s,\n" % str(
                self.decoder_mask_map_generator)
        else:
            repr += "  Do not use decoder masking,\n"
        repr += ")"
        return repr


def normalize_prepared_image_path(prepared_image_path, path_replace=()):
    """ Đổi đường dẫn mount cũ sang đường dẫn của máy train (như dataset.py của AI01). """
    normalized = prepared_image_path.replace('/mnt/fujinetrd-data',
                                             '/data/nas-server/data')
    normalized = normalized.replace('Prepared_Dataset_v2', 'Prepared_Dataset')
    for item in path_replace or ():
        old, new = item.split('=', 1)
        normalized = normalized.replace(old, new)
    return normalized


def read_mapping(setting, path_replace=()):
    """ Mapping JSON: {well_id: {prepared_image_path, available_frames, ...}}. """
    with open(setting, encoding='utf-8') as f:
        mapping = json.load(f)
    clips = {}
    for well_id, info in mapping.items():
        path, frames = info.get('prepared_image_path'), info.get(
            'available_frames')
        if path and frames:
            clips[well_id] = (normalize_prepared_image_path(
                path, path_replace), [str(frame) for frame in frames])
    return clips


def read_list(setting, root=''):
    """ train.txt/val.txt: mỗi dòng là một .../<well_id>/<frame>.npy; gom các dòng theo well. """
    root = root or os.path.dirname(os.path.abspath(setting))
    wells = {}
    with open(setting, encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            well_path, name = os.path.split(line)
            wells.setdefault(well_path, []).append(os.path.splitext(name)[0])
    # os.path.join giữ nguyên đường dẫn nếu nó đã là tuyệt đối
    return {
        os.path.basename(path): (os.path.join(root, path), frames)
        for path, frames in wells.items()
    }


class TimelapseVideoMAE(torch.utils.data.Dataset):
    """ Mỗi well là một video, tương ứng class HybridVideoMAE của VideoMAEv2.

    Parameters
    ----------
    setting : list[str]
        Một hoặc nhiều file .json (mapping) hoặc .txt (danh sách ảnh).
    split_file, split_key :
        JSON {"train_wells": [...], "val_wells": [...]}; chỉ lấy các well trong split_key.
    new_length, new_step :
        Số frame T của một clip và bước lấy mẫu.
    drop_frame_prob : float
        Xác suất bỏ ngẫu nhiên mỗi frame trước khi lấy clip (chỉ khi train).
    num_sample : int
        Số mask khác nhau cho mỗi clip đọc lên (repeated augmentation của VideoMAEv2).
    """

    def __init__(self,
                 root,
                 setting,
                 train=True,
                 split_file='',
                 split_key='train_wells',
                 path_replace=(),
                 new_length=32,
                 new_step=1,
                 drop_frame_prob=0.,
                 crop_size=256,
                 transform=None,
                 num_sample=1):

        super(TimelapseVideoMAE, self).__init__()
        self.train = train
        self.new_length = new_length
        self.new_step = new_step
        self.num_segments = 1
        self.skip_length = self.new_length * self.new_step
        self.drop_frame_prob = drop_frame_prob if train else 0.
        self.crop_size = crop_size
        self.transform = transform
        self.num_sample = num_sample

        self.clips = self._make_dataset(root, setting, split_file, split_key,
                                        path_replace)
        if len(self.clips) == 0:
            raise RuntimeError("Found 0 wells in: %s (split_file=%s, %s)" %
                               (setting, split_file, split_key))
        # Báo lỗi ngay nếu sai đường dẫn, thay vì để __getitem__ thử mãi các well khác.
        self._load_frame(self.clips[0][1], self.clips[0][2][0])
        lengths = [len(frames) for _, _, frames in self.clips]
        print("%s: %d wells, %d frames (per well: min %d, max %d)" %
              ('Train' if train else 'Val', len(lengths), sum(lengths),
               min(lengths), max(lengths)))

    def __getitem__(self, index):
        well_id, well_path, frames = self.clips[index]
        try:
            if self.drop_frame_prob > 0:
                kept = [
                    f for f in frames if random.random() > self.drop_frame_prob
                ]
                frames = kept or frames
            segment_indices, skip_offsets = self._sample_train_indices(
                len(frames))
            frame_id_list = self.get_frame_id_list(
                len(frames), segment_indices, skip_offsets)
            images = np.stack(
                [self._load_frame(well_path, frames[i]) for i in frame_id_list])
        except Exception as e:
            if not self.train:
                raise
            print("Failed to load well {} with error {}".format(well_id, e))
            index = random.randint(0, len(self.clips) - 1)
            return self.__getitem__(index)

        if not self.train:
            # Mask cố định theo index để val loss giữa các epoch so sánh được với nhau.
            state = np.random.get_state()
            np.random.seed(index)
            sample = self.transform(images)
            np.random.set_state(state)
            return sample

        if self.num_sample > 1:
            samples = [self.transform(images) for _ in range(self.num_sample)]
            process_data, encoder_mask, decoder_mask = zip(*samples)
            return list(process_data), list(encoder_mask), list(decoder_mask)
        return self.transform(images)

    def __len__(self):
        return len(self.clips)

    def _make_dataset(self, root, setting, split_file, split_key,
                      path_replace):
        wells = {}
        for path in setting:
            if path.endswith('.json'):
                wells.update(read_mapping(path, path_replace))
            else:
                wells.update(read_list(path, root))
        if split_file:
            with open(split_file, encoding='utf-8') as f:
                keep = set(json.load(f)[split_key])
            print("%s: %d/%d wells found in data_path" %
                  (split_key, len(keep & set(wells)), len(keep)))
            wells = {k: v for k, v in wells.items() if k in keep}
        # Tên frame là thời gian (vd 0001522) nên sắp theo số để đúng thứ tự thời gian.
        return [(well_id, path, sorted(frames, key=int))
                for well_id, (path, frames) in sorted(wells.items())]

    def _load_frame(self, well_path, frame):
        path = os.path.join(well_path, frame + '.npy')
        image = np.load(path, mmap_mode='r')  # [11, H, W, 1]
        if image.ndim == 4:
            image = image[..., 0]
        if image.ndim != 3 or image.shape[0] != NUM_Z:
            raise ValueError('%s: expected [11, H, W, 1], got %s' %
                             (path, image.shape))
        # Crop giữa như v4: ảnh 400 -> [72:-72], ảnh 600 -> [172:-172]
        size = self.crop_size
        top, left = (image.shape[1] - size) // 2, (image.shape[2] - size) // 2
        if top < 0 or left < 0:
            raise ValueError('%s: image is smaller than %d' % (path, size))
        return np.array(image[:, top:top + size, left:left + size])

    def _sample_train_indices(self, num_frames):
        average_duration = (num_frames - self.skip_length +
                            1) // self.num_segments
        if average_duration > 0:
            offsets = np.multiply(
                list(range(self.num_segments)), average_duration)
            if self.train:
                offsets = offsets + np.random.randint(
                    average_duration, size=self.num_segments)
            else:
                offsets = offsets + average_duration // 2  # AI01: clip giữa well
        else:
            offsets = np.zeros((self.num_segments, ))

        skip_offsets = np.zeros(self.skip_length // self.new_step, dtype=int)
        return offsets + 1, skip_offsets

    def get_frame_id_list(self, duration, indices, skip_offsets):
        # Well ngắn hơn clip: frame cuối được lặp lại cho đủ T.
        frame_id_list = []
        for seg_ind in indices:
            offset = int(seg_ind)
            for i, _ in enumerate(range(0, self.skip_length, self.new_step)):
                if offset + skip_offsets[i] <= duration:
                    frame_id = offset + skip_offsets[i] - 1
                else:
                    frame_id = offset - 1
                frame_id_list.append(frame_id)
                # AI01: bản gốc dùng `<` nên không bao giờ lấy tới frame cuối của video.
                if offset + self.new_step <= duration:
                    offset += self.new_step
        return frame_id_list
