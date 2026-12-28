"""Offline video_v1 tests: shapes, temporal attention, masking, loss, data, transfer, training."""

import ast
from contextlib import redirect_stdout
import io
import logging
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, SwinConfig

from video_v1.ai01_backbone_video_v1 import (
    VideoSwinBackbone, VideoSwinConfig, WindowAttention3D, VideoSwinBlock, allowed_pairs,
    merge_time, window_partition, window_reverse,
)
from video_v1.ai01_data_video_v1 import (
    AI01ClipTrainDataset, AI01ClipValidationDataset, drop_frames, random_clip, split_clips,
)
from video_v1.ai01_model_video_v1 import AI01VideoSwinMAE
from video_v1.ai01_transfer_video_v1 import (
    attach_backbone, export_encoder, load_ai01_encoder, load_exported_backbone,
)


def small_config(**changes):
    return VideoSwinConfig(**{"image_size": 64, "embed_dim": 24, "depths": (2, 2, 2, 2), **changes})


def assert_same(left, right, **tolerance):
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, **(tolerance or {"rtol": 0, "atol": 0}))


class BackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(0)
        cls.small = VideoSwinBackbone(small_config()).eval()

    @torch.no_grad()
    def test_tiny_output_matches_v4_swin_contract(self):
        maps = VideoSwinBackbone().eval()(torch.randn(3, 11, 256, 256)).feature_maps
        self.assertEqual([tuple(x.shape) for x in maps],
                         [(3, 96, 64, 64), (3, 192, 32, 32), (3, 384, 16, 16), (3, 768, 8, 8)])

    @torch.no_grad()
    def test_any_clip_length_and_4d_equals_5d(self):
        for time in (1, 3, 8, 10, 22, 32):
            with self.subTest(time=time):
                clip = torch.randn(time, 11, 64, 64)
                maps = self.small(clip).feature_maps
                self.assertEqual([x.shape[0] for x in maps], [time] * 4)
                self.assertTrue(all(torch.isfinite(x).all() for x in maps))
                assert_same(maps, self.small(clip.unsqueeze(0)).feature_maps)

    @torch.no_grad()
    def test_clips_never_mix_and_frame_order_is_kept(self):
        clips = torch.randn(2, 10, 11, 64, 64)
        together = self.small(clips).feature_maps
        separate = [self.small(clip).feature_maps for clip in clips]
        assert_same(together, [torch.cat(pair) for pair in zip(*separate)], rtol=1e-4, atol=1e-5)
        x = torch.arange(2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6)
        self.assertTrue(torch.equal(merge_time(x)[1 * 3 + 2, :, 3, 4], x[1, 2, 3, 4]))

    @torch.no_grad()
    def test_changing_one_frame_changes_other_frames(self):
        clip = torch.randn(16, 11, 64, 64)
        changed = clip.clone()
        changed[5] += 1
        difference = (self.small(clip).feature_maps[0] - self.small(changed).feature_maps[0]).abs().amax((1, 2, 3))
        self.assertTrue((difference[:8] > 0).all())    # Same 8-frame window.
        self.assertTrue((difference[8:12] > 0).all())  # Reached by the shifted window.

    def test_window_round_trip_and_shift_mask(self):
        x = torch.randn(2, 8, 8, 16, 3)
        windows = window_partition(x, (4, 8, 8))
        self.assertEqual(tuple(windows.shape), (2 * 2 * 1 * 2, 256, 3))
        self.assertTrue(torch.equal(window_reverse(windows, (4, 8, 8), (8, 8, 16)), x))
        self.assertIsNone(allowed_pairs((8, 8, 8), (8, 8, 8), (4, 8, 8), (0, 0, 0), "cpu"))
        # T=8, window 4, shift 2: rolled order is 2 3 4 5 | 6 7 0 1; 6,7 must not see 0,1.
        allowed = allowed_pairs((8, 1, 1), (8, 1, 1), (4, 1, 1), (2, 0, 0), "cpu")
        self.assertTrue(allowed[0].all())
        block = torch.ones(2, 2)
        self.assertTrue(torch.equal(allowed[1], torch.block_diag(block, block).bool()))
        # T=3 padded to 4: nobody attends to the padding token.
        allowed = allowed_pairs((3, 1, 1), (4, 1, 1), (4, 1, 1), (0, 0, 0), "cpu")
        self.assertEqual(allowed[0, 0].tolist(), [True, True, True, False])

    def test_small_window_bias_uses_true_offsets(self):
        attention = WindowAttention3D(8, (4, 4, 4), 2)
        with torch.no_grad():
            attention.relative_position_bias_table.copy_(torch.arange(7 ** 3 * 2).reshape(-1, 2))
        window = (3, 2, 4)
        bias = attention.position_bias(window)[0, 0]
        positions = [(t, h, w) for t in range(3) for h in range(2) for w in range(4)]
        for i, a in enumerate(positions):
            for j, b in enumerate(positions):
                t, h, w = (x - y + 3 for x, y in zip(a, b))
                self.assertEqual(bias[i, j].item(), ((t * 7 + h) * 7 + w) * 2)

    @torch.no_grad()
    def test_attention_matches_torchvision_video_swin(self):
        try:
            from torchvision.models.video.swin_transformer import ShiftedWindowAttention3d
        except (ImportError, RuntimeError) as error:
            self.skipTest(f"torchvision unavailable: {error}")
        for shifted in (False, True):
            block = VideoSwinBlock(small_config(), 24, 3, shifted, 0.0).eval()
            reference = ShiftedWindowAttention3d(24, [8, 8, 8], [4 * shifted] * 3, 3).eval()
            reference.load_state_dict({**block.attn.state_dict(),
                                       "relative_position_index": reference.relative_position_index}, strict=True)
            x = torch.randn(2, 16, 16, 24, 24)
            torch.testing.assert_close(block.attention(x), reference(x), rtol=1e-4, atol=1e-5)

    def test_rejects_wrong_input(self):
        for shape in ((11, 64, 64), (2, 3, 64, 64), (2, 11, 60, 64)):
            with self.assertRaises(ValueError):
                self.small(torch.zeros(shape))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        cls.model = AI01VideoSwinMAE(encoder_config=small_config())

    def test_default_mask_hides_48_of_64_blocks(self):
        mask = AI01VideoSwinMAE().make_mask(2, "cpu")
        self.assertEqual(mask.sum(1).tolist(), [3072, 3072])
        blocks = mask.reshape(2, 8, 8, 8, 8).permute(0, 1, 3, 2, 4).flatten(3)
        self.assertTrue(torch.equal(blocks.all(-1), blocks.any(-1)))
        self.assertEqual(blocks.all(-1).sum((1, 2)).tolist(), [48, 48])

    @torch.no_grad()
    def test_hidden_pixels_never_reach_the_encoder_in_any_frame(self):
        model = self.model.eval()
        clip = torch.randn(1, 9, 11, 64, 64)
        mask = model.make_mask(1, "cpu")
        hidden = mask.reshape(1, 1, 1, 16, 16).repeat_interleave(4, -2).repeat_interleave(4, -1)
        changed = torch.where(hidden, torch.full_like(clip, 100.0), clip)
        assert_same(model.forward_encoder(clip, mask), model.forward_encoder(changed, mask))
        no_mask = torch.zeros_like(mask)
        assert_same(model.forward_encoder(clip, no_mask), model.backbone(clip).feature_maps)

    @torch.no_grad()
    def test_loss_equals_direct_pixel_mse_and_ignores_visible_area(self):
        model = self.model.eval()
        clip = torch.randn(2, 3, 11, 64, 64)
        loss, prediction, mask = model(clip)
        self.assertEqual(tuple(prediction.shape), (6, 256, 176))
        raw, composite = model.reconstruct(clip, mask)
        self.assertEqual(raw.shape, clip.shape)
        hidden = mask.reshape(2, 1, 1, 16, 16).repeat_interleave(4, -2).repeat_interleave(4, -1).expand_as(clip)
        torch.testing.assert_close(loss, (raw - clip).square()[hidden].mean(), rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(composite[~hidden], clip[~hidden])
        torch.testing.assert_close(model.frame_losses(clip, prediction, mask).mean(), loss)
        target = model.patchify(clip.flatten(0, 1))
        torch.testing.assert_close(model.unpatchify(target), clip.flatten(0, 1), rtol=0, atol=0)
        visible = ~mask.repeat_interleave(3, 0)
        self.assertEqual(model.forward_loss(clip, target + visible.unsqueeze(-1) * 10, mask).item(), 0.0)

    def test_gradients_reach_everything_with_and_without_checkpointing(self):
        model = self.model.train()
        clip, mask, results = torch.randn(1, 9, 11, 64, 64), model.make_mask(1, "cpu"), []
        for enabled in (False, True):
            model.set_gradient_checkpointing(enabled)
            model.zero_grad(set_to_none=True)
            model(clip, mask)[0].backward()
            self.assertEqual([name for name, p in model.named_parameters() if p.grad is None], [])
            results.append([p.grad.clone() for p in model.parameters()])
        model.set_gradient_checkpointing(False)
        model.zero_grad(set_to_none=True)
        assert_same(*results, rtol=1e-4, atol=1e-6)


class TransferTests(unittest.TestCase):
    def test_export_attach_and_mask2former_forward(self):
        torch.manual_seed(2)
        source = VideoSwinBackbone(small_config(image_size=128)).eval()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "encoder.pt"
            export_encoder(source, path)
            backbone = load_exported_backbone(path, drop_path_rate=0.1).eval()
            with self.assertRaisesRegex(ValueError, "window_size"):
                load_ai01_encoder(VideoSwinBackbone(small_config(window_size=(4, 8, 8))), path)
            with self.assertRaises(TypeError):
                load_ai01_encoder(torch.nn.Linear(1, 1), path)
        swin = SwinConfig(image_size=128, num_channels=11, embed_dim=24, depths=[2, 2, 2, 2],
                          num_heads=[3, 6, 12, 24], out_features=["stage1", "stage2", "stage3", "stage4"])
        model = Mask2FormerForUniversalSegmentation(
            Mask2FormerConfig(backbone_config=swin.to_dict(), num_labels=2, num_queries=7)).eval()
        with self.assertRaisesRegex(ValueError, "channels"):
            attach_backbone(model, VideoSwinBackbone(small_config(embed_dim=48)))
        attach_backbone(model, backbone)
        images = torch.randn(3, 11, 128, 128)
        with torch.no_grad():
            assert_same(source(images).feature_maps, model.model.pixel_level_module.encoder(images).feature_maps)
            output = model(pixel_values=images)
        self.assertEqual(tuple(output.class_queries_logits.shape), (3, 7, 3))
        self.assertEqual(tuple(output.masks_queries_logits.shape), (3, 7, 32, 32))


def write_wells(root, wells):
    """Every pixel of a frame stores its position in the well, to check order."""
    lines = []
    for name, count in wells.items():
        (root / name).mkdir(parents=True)
        for frame in range(count):
            file = root / name / f"{frame:07d}.npy"
            np.save(file, np.full((11, 256, 256, 1), frame, dtype=np.uint8))
            lines.append(file.relative_to(root).as_posix())
    return lines


class DataTests(unittest.TestCase):
    def test_split_and_random_clips(self):
        self.assertEqual([len(c) for c in split_clips(list(range(69)), 32)], [23, 23, 23])
        for count in (1, 22, 32, 33, 93):
            clips = split_clips(list(range(count)), 32)
            self.assertEqual(sum(clips, []), list(range(count)))
            self.assertLessEqual(max(map(len, clips)), 32)
        random.seed(0)
        starts = set()
        for _ in range(300):
            clip = random_clip(list(range(74)), 32)
            self.assertEqual(clip, sorted(set(clip)))
            self.assertLessEqual(len(clip), 32)
            starts.add(random_clip(list(range(34)), 32, frame_drop=False)[0])
        self.assertEqual(starts, {0, 1, 2})
        self.assertEqual(random_clip(list(range(22)), 32, frame_drop=False), list(range(22)))
        self.assertTrue(drop_frames([1]))

    def test_datasets_keep_time_order_and_metric_file_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lines = write_wells(root, {"2/a": 5, "3/b": 3})
            (root / "all.txt").write_text("\n".join(reversed(lines)), encoding="utf-8")
            options = {"manifest": root / "all.txt", "clip_len": 2}
            validation = AI01ClipValidationDataset(**options)
            spec = validation.preprocessing
            position = []
            for index in range(len(validation)):
                values = validation[index][:, 0, 0, 0]
                position += ((values * spec["std"] + spec["mean"]) * 255).round().int().tolist()
            self.assertEqual(position, [0, 1, 2, 3, 4, 0, 1, 2])
            self.assertEqual([int(file.stem) for file in validation.files], position)
            train = AI01ClipTrainDataset(**options, clips_per_well=3, frame_drop=False)
            self.assertEqual(len(train), 6)
            self.assertEqual(tuple(train[0].shape), (2, 11, 256, 256))


class PipelineTests(unittest.TestCase):
    def test_train_resume_guard_evaluate_and_visualize(self):
        from video_v1.ai01_evaluate_video_v1 import main as evaluate, parser as evaluate_parser
        from video_v1.ai01_train_video_v1 import main as train, parser as train_parser
        from video_v1.ai01_visualize_video_v1 import main as visualize, parser as visualize_parser

        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary), Path(temporary) / "run"
            lines = write_wells(root, {"2/a": 3, "2/b": 3})
            (root / "train.txt").write_text("\n".join(lines[:3]), encoding="utf-8")
            (root / "val.txt").write_text("\n".join(lines[3:]), encoding="utf-8")
            common = ["--val_manifest", str(root / "val.txt"), "--device", "cpu", "--clip_len", "2"]
            try:
                with redirect_stdout(io.StringIO()):
                    options = ["--manifest", str(root / "train.txt"), "--output_dir", str(output), *common,
                               "--epochs", "1", "--warmup_epochs", "0", "--clips_per_well", "1",
                               "--feature_samples", "1", "--gradient_checkpointing"]
                    train(train_parser().parse_args(options))
                    with self.assertRaises(FileExistsError):
                        train(train_parser().parse_args(options))
                    with self.assertRaisesRegex(ValueError, "batch_size 1"):
                        train(train_parser().parse_args([*options, "--batch_size", "2"]))
                    self.assertTrue((output / "encoder-last.pt").is_file())
                    load_exported_backbone(output / "encoder-best.pt")
                    checkpoint = ["--checkpoint", str(output / "checkpoint-last.pt")]
                    report = evaluate(evaluate_parser().parse_args(
                        [*checkpoint, *common, "--output_dir", str(root / "evaluation")]))
                    self.assertEqual(report["num_frames"], 3)
                    visualize(visualize_parser().parse_args(
                        [*checkpoint, *common, "--output", str(root / "view.png")]))
                    self.assertGreater((root / "view.png").stat().st_size, 0)
            finally:
                logger = logging.getLogger("ai01_ssl")
                for handler in list(logger.handlers):
                    logger.removeHandler(handler)
                    handler.close()


class LayoutTests(unittest.TestCase):
    def test_versions_stay_independent(self):
        packages = {"v1", "v2", "video_v1"}
        for package in ("utils", *packages):
            for path in (ROOT / package).glob("ai01_*.py"):
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    names = ([node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else
                             [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
                    for name in names:
                        self.assertNotIn(name.split(".")[0], packages - {package}, str(path))
        for path in (ROOT / "video_v1").glob("ai01_*.py"):
            self.assertTrue(path.stem.endswith("_video_v1"), path.name)


if __name__ == "__main__":
    unittest.main()
