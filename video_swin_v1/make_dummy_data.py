# AI01: file viết mới. Tạo dữ liệu giả có cùng cấu trúc với dữ liệu thật để chạy thử.
"""
<output>/
├── Prepared_Dataset/Data_Part12/<label>/<well_id>/<frame>.npy   uint8 [11, 400, 400, 1]
├── Prepared_Dataset/data_part5/<well_id>/<frame>.npy            uint8 [11, 600, 600, 1]
├── dummy_mapping.json    {well_id: {prepared_image_path, available_frames, ...}}
├── dummy_splits.json     {train_wells, val_wells, test_wells}
└── train.txt, val.txt    mỗi dòng một đường dẫn .npy
"""
import argparse
import json
from pathlib import Path

import numpy as np


def make_well(folder, num_frames, size, rng):
    """ Một "phôi" tròn trôi chậm, bên trong có đốm "PN" xuất hiện ở khoảng giữa chuỗi. """
    folder.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[:size, :size]
    cy, cx = size / 2 + rng.uniform(-15, 15, 2)
    vy, vx = rng.uniform(-0.6, 0.6, 2)
    frames = []
    for t in range(num_frames):
        cy, cx = cy + vy, cx + vx
        distance = np.hypot(y - cy, x - cx)
        spot = np.hypot(y - cy - 20, x - cx + 15) < 14
        stack = []
        for z in range(11):
            image = 120 + 50 * (distance < 90) - 40 * (abs(distance - 90) < 4)
            if num_frames // 4 <= t < 3 * num_frames // 4:
                image = image + spot * (45 - 8 * abs(z - 5))  # rõ nhất ở Z05
            stack.append(image + rng.normal(0, 6, image.shape))
        name = '%07d' % (t * 1500 + int(rng.integers(0, 60)))
        array = np.clip(np.stack(stack), 0, 255).astype(np.uint8)[..., None]
        np.save(folder / (name + '.npy'), array)
        frames.append(name)
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='dummy_data')
    parser.add_argument('--num_wells', type=int, default=6)
    parser.add_argument('--num_frames', type=int, default=36)
    args = parser.parse_args()
    assert args.num_wells >= 3, 'cần ít nhất 3 well (2 train, 1 val)'

    root, rng = Path(args.output).resolve(), np.random.default_rng(0)
    mapping, relative = {}, {}
    for i in range(args.num_wells):
        well_id = '2023010%d120000_%d_A%d' % (i % 9 + 1, i + 1, i % 5 + 1)
        # Well đầu: ảnh 600 như part 4/5. Well thứ hai: chuỗi ngắn hơn một clip.
        if i == 0:
            size, folder = 600, Path('Prepared_Dataset/data_part5') / well_id
        else:
            size, folder = 400, Path(
                'Prepared_Dataset/Data_Part12') / str(i % 4) / well_id
        length = max(3, args.num_frames // 2) if i == 1 else args.num_frames
        frames = make_well(root / folder, length, size, rng)
        relative[well_id] = [(folder / (f + '.npy')).as_posix() for f in frames]
        mapping[well_id] = {
            'original_image_path': '...',
            'cropped_image_path': '...',
            'prepared_image_path': (root / folder).as_posix(),
            'slice_list': ['%05d.jpg' % (z + 1) for z in range(11)],
            'available_frames': frames,
        }

    wells = list(mapping)
    num_val = max(1, args.num_wells // 3)
    splits = {
        'train_wells': wells[:-num_val],
        'val_wells': wells[-num_val:],
        'test_wells': []
    }
    (root / 'dummy_mapping.json').write_text(
        json.dumps(mapping, indent=2), encoding='utf-8')
    (root / 'dummy_splits.json').write_text(
        json.dumps(splits, indent=2), encoding='utf-8')
    for name, key in (('train.txt', 'train_wells'), ('val.txt', 'val_wells')):
        lines = [line for well in splits[key] for line in relative[well]]
        (root / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('Created %d wells in %s' % (len(wells), root))


if __name__ == '__main__':
    main()
