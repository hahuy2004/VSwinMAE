# AI01: file viết mới. Chạy: cd video_swin_v1 && python -m unittest test_video_swin_mae -v
"""Test trên CPU với dữ liệu giả, không cần dữ liệu thật hay GPU."""
import importlib.util
import json
import logging
import random
import subprocess
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import build_pretraining_dataset, build_validation_dataset
from dataset.masking_generator import TubeMaskingGenerator
from engine_for_pretraining import compute_loss, get_labels
from models import pretrain_videoswinmae_tiny_patch244_window877
from models.swin_transformer import SwinTransformer3D

REFERENCE = (HERE.parent / 'references/Video-Swin-Transformer/mmaction/models'
             / 'backbones/swin_transformer.py')


def load_reference_swin():
    """ Nạp nguyên file gốc; chỉ giả lập mmcv/mmaction vì chúng không tham gia tính toán. """
    def module(name, **attributes):
        result = types.ModuleType(name)
        result.__path__ = []
        result.__dict__.update(attributes)
        sys.modules[name] = result

    class Registry:
        def register_module(self):
            return lambda cls: cls

    module('mmcv')
    module('mmcv.runner', load_checkpoint=None)
    module('mmaction')
    module('mmaction.utils', get_root_logger=logging.getLogger)
    module('reference_models')
    module('reference_models.builder', BACKBONES=Registry())
    module('reference_models.backbones')
    name = 'reference_models.backbones.swin_transformer'
    spec = importlib.util.spec_from_file_location(name, REFERENCE)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result.SwinTransformer3D


def tube_mask(batch, size, ratio=0.75):
    generator = TubeMaskingGenerator(size, ratio)
    return torch.stack([torch.from_numpy(generator()).flatten() for _ in range(batch)]).bool()


class ReferenceTest(unittest.TestCase):

    @unittest.skipUnless(REFERENCE.is_file(), 'thiếu thư mục references/')
    @torch.no_grad()
    def test_same_output_as_original_video_swin(self):
        torch.manual_seed(0)
        settings = dict(patch_size=(2, 4, 4), in_chans=11, window_size=(8, 7, 7), patch_norm=True)
        original = load_reference_swin()(**settings).eval()
        ours = SwinTransformer3D(**settings).eval()
        ours.load_state_dict(original.state_dict(), strict=True)
        for frames in (4, 20):  # ngắn hơn và dài hơn cửa sổ thời gian (8 token = 16 frame)
            x = torch.randn(1, 11, frames, 128, 128)
            torch.testing.assert_close(ours(x), original(x), rtol=0, atol=0)


class PretrainTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        np.random.seed(0)
        cls.model = pretrain_videoswinmae_tiny_patch244_window877(all_frames=4).eval()

    def test_tube_mask(self):
        mask = TubeMaskingGenerator((16, 8, 8), 0.75)()
        self.assertEqual(mask.shape, (16, 64))
        self.assertTrue((mask == mask[0]).all())  # mọi mốc thời gian che cùng vị trí
        self.assertEqual(mask[0].sum(), 48)

    def test_output_shape_loss_and_gradients(self):
        model = pretrain_videoswinmae_tiny_patch244_window877(all_frames=4)
        images, mask = torch.randn(2, 11, 4, 256, 256), tube_mask(2, (2, 8, 8))
        labels = get_labels(images, ~mask, 32, 2, True)
        outputs = model(images, mask, ~mask)
        self.assertEqual(tuple(outputs.shape), (2, 2 * 48, 11 * 2 * 32 * 32))
        self.assertEqual(outputs.shape, labels.shape)
        loss = compute_loss(outputs, labels, mask, ~mask)
        torch.testing.assert_close(loss, (outputs - labels).square().mean())
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        self.assertEqual(missing, [])  # DDP cần mọi tham số đều có gradient

    @torch.no_grad()
    def test_masked_pixels_never_leak(self):
        images, mask = torch.randn(1, 11, 4, 256, 256), tube_mask(1, (2, 8, 8))
        pixel = mask.reshape(1, 1, 2, 8, 8)
        for dim, repeat in ((2, 2), (3, 32), (4, 32)):
            pixel = pixel.repeat_interleave(repeat, dim)
        noise = torch.randn_like(images)
        before = self.model(images, mask)
        after = self.model(torch.where(pixel, noise, images), mask)
        torch.testing.assert_close(after, before, rtol=0, atol=0)
        visible_changed = self.model(torch.where(pixel, images, noise), mask)
        self.assertFalse(torch.allclose(visible_changed, before))

    def test_labels_are_pixels_of_the_masked_cube(self):
        images = torch.randn(1, 11, 4, 256, 256)
        mask = torch.zeros(1, 2, 8, 8, dtype=torch.bool)
        mask[0, 1, 2, 5] = True
        mask = mask.flatten(1)
        labels = get_labels(images, ~mask, 32, 2, False)
        cube = images[0, :, 2:4, 64:96, 160:192]
        from dataset.pretrain_datasets import AI01_MEAN, AI01_STD
        expected = (cube * AI01_STD + AI01_MEAN).permute(1, 2, 3, 0).reshape(1, 1, -1)
        torch.testing.assert_close(labels, expected)

    @torch.no_grad()
    def test_decoder_masking_and_tubelet_one(self):
        images, mask = torch.randn(1, 11, 4, 256, 256), tube_mask(1, (2, 8, 8))
        decode_mask = torch.ones_like(mask)
        decode_mask[:, ::2] = False
        self.assertEqual(self.model(images, mask, decode_mask).shape[1], 64)
        model = pretrain_videoswinmae_tiny_patch244_window877(all_frames=2, tubelet_size=1).eval()
        mask = tube_mask(1, (2, 8, 8))
        self.assertEqual(tuple(model(images[:, :, :2], mask).shape), (1, 96, 11 * 32 * 32))


class BackboneTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            from models.ai01_backbone import VideoSwinBackbone
        except ImportError as error:
            raise unittest.SkipTest('cần transformers: %s' % error)
        torch.manual_seed(0)
        cls.backbone = VideoSwinBackbone().eval()

    @torch.no_grad()
    def test_same_input_output_as_v4(self):
        for frames in (1, 3, 8):  # 3 là batch ảnh đơn lặp lại của v4
            maps = self.backbone(torch.randn(frames, 11, 256, 256)).feature_maps
            self.assertEqual([tuple(m.shape) for m in maps],
                             [(frames, 96, 64, 64), (frames, 192, 32, 32),
                              (frames, 384, 16, 16), (frames, 768, 8, 8)])

    @torch.no_grad()
    def test_frames_exchange_information(self):
        clip = torch.randn(8, 11, 256, 256)
        changed = clip.clone()
        changed[0] += 1
        for a, b in zip(self.backbone(clip).feature_maps, self.backbone(changed).feature_maps):
            self.assertTrue(((a - b).abs().amax((1, 2, 3)) > 0).all())

    def test_inside_mask2former(self):
        from models.ai01_backbone import VideoSwinBackbone, attach_backbone
        from transformers import (
            Mask2FormerConfig, Mask2FormerForUniversalSegmentation, SwinConfig)
        config = Mask2FormerConfig(
            backbone_config=SwinConfig(
                image_size=256, num_channels=11, embed_dim=96, depths=[1, 1, 1, 1],
                num_heads=[3, 6, 12, 24], window_size=8,
                out_features=['stage1', 'stage2', 'stage3', 'stage4']),
            num_labels=2, num_queries=7, encoder_layers=1, decoder_layers=2)
        model = attach_backbone(Mask2FormerForUniversalSegmentation(config), VideoSwinBackbone())
        masks = torch.zeros(2, 256, 256)
        masks[0], masks[1, 100:150, 100:150] = 1, 1
        output = model(
            pixel_values=torch.randn(3, 11, 256, 256),
            mask_labels=[masks] * 3, class_labels=[torch.tensor([0, 1])] * 3)
        self.assertEqual(tuple(output.masks_queries_logits.shape), (3, 7, 64, 64))
        output.loss.backward()
        encoder = model.model.pixel_level_module.encoder
        self.assertGreater(encoder.encoder.patch_embed.proj.weight.grad.abs().sum().item(), 0)


class PipelineTest(unittest.TestCase):

    def run_script(self, *arguments):
        result = subprocess.run(
            [sys.executable, *map(str, arguments)], cwd=HERE, capture_output=True,
            text=True, encoding='utf-8', errors='replace')
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
        return result.stdout

    def test_dummy_data_train_resume_and_transfer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / 'data', root / 'output'
            self.run_script('make_dummy_data.py', '--output', data, '--num_frames', 6)

            # Hai cách khai báo dữ liệu phải cho cùng một danh sách well và frame.
            common = dict(
                data_root='', path_replace=[], num_frames=4, sampling_rate=1, num_sample=1,
                drop_frame_prob=0.2, mask_type='tube', mask_ratio=0.75, decoder_mask_ratio=0.,
                window_size=(2, 8, 8))
            by_mapping = Namespace(
                data_path=[str(data / 'dummy_mapping.json')], val_data_path=[],
                split_file=str(data / 'dummy_splits.json'), **common)
            by_list = Namespace(
                data_path=[str(data / 'train.txt')], val_data_path=[str(data / 'val.txt')],
                split_file='', **common)
            for build in (build_pretraining_dataset, build_validation_dataset):
                a, b = build(by_mapping), build(by_list)
                self.assertEqual([(c[0], c[2]) for c in a.clips], [(c[0], c[2]) for c in b.clips])
            train, val = build_pretraining_dataset(by_mapping), build_validation_dataset(by_mapping)
            random.seed(0)
            for i in range(len(train)):  # gồm một well ảnh 600 và một well ngắn hơn clip
                self.assertEqual(tuple(train[i][0].shape), (11, 4, 256, 256))
            self.assertEqual(train.get_frame_id_list(3, [1], [0] * 4), [0, 1, 2, 2])
            torch.testing.assert_close(val[0][0], val[0][0])
            np.testing.assert_array_equal(val[0][1], val[0][1])

            options = [
                'run_mae_pretraining.py', '--data_path', data / 'dummy_mapping.json',
                '--split_file', data / 'dummy_splits.json', '--output_dir', output,
                '--num_frames', 4, '--batch_size', 1, '--update_freq', 2, '--warmup_epochs', 0,
                '--save_ckpt_freq', 1, '--num_workers', 0, '--device', 'cpu', '--no_pin_mem']
            self.run_script(*options, '--epochs', 1)
            log = self.run_script(*options, '--epochs', 2, '--with_checkpoint')
            self.assertIn('Resume checkpoint', log)
            lines = [json.loads(x) for x in (output / 'log.txt').read_text().splitlines()]
            self.assertEqual([x['epoch'] for x in lines], [0, 1])
            self.assertTrue(all(np.isfinite([x['train_loss'], x['val_loss']]).all() for x in lines))

            self.run_script('run_videoswinmae_vis.py', '--checkpoint', output / 'checkpoint-1.pth',
                            '--device', 'cpu', '--num_show', 2, '--save_path', root / 'view.png')
            self.assertTrue((root / 'view.png').is_file())

            try:
                from models.ai01_backbone import build_backbone
            except ImportError:
                return
            path = output / 'checkpoint-1.pth'
            backbone = build_backbone(str(path)).eval()
            model = pretrain_videoswinmae_tiny_patch244_window877(all_frames=4).eval()
            model.load_state_dict(torch.load(path, weights_only=True)['model'])
            clip = torch.randn(4, 11, 256, 256)
            with torch.no_grad():
                # Không che gì: stage 4 của backbone phải trùng encoder lúc pretrain.
                nothing_masked = torch.zeros(1, 2 * 64, dtype=torch.bool)
                expected = model.encoder(clip.transpose(0, 1)[None], nothing_masked)
                actual = backbone(clip).feature_maps[3][::2].flatten(2).transpose(1, 2)
            # eps của LayerNorm giống nhau nên chỉ lệch do làm tròn
            torch.testing.assert_close(actual.reshape(1, 128, 768), expected, rtol=1e-4, atol=1e-4)


if __name__ == '__main__':
    unittest.main()
