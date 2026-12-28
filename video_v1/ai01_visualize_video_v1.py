r"""Save original / masked / reconstructed / error images for several frames of one clip.

python -m video_v1.ai01_visualize_video_v1 --checkpoint OUT/checkpoint-last.pt \
    --val_manifest Prepared_Dataset/validation.txt --clip 0 --z 5 --output clip0_z5.png
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch

from .ai01_data_video_v1 import AI01ClipValidationDataset
from .ai01_model_video_v1 import AI01VideoSwinMAE, TRAINING_FORMAT, checkpoint_model_config


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--checkpoint", required=True, help="Full checkpoint-last.pt (the decoder is needed)")
    result.add_argument("--val_manifest", required=True)
    result.add_argument("--output", required=True, help="PNG path")
    result.add_argument("--clip", type=int, default=0, help="Validation clip index")
    result.add_argument("--z", type=int, default=5, help="Zero-based Z slice")
    result.add_argument("--frames", type=int, nargs="+", help="Zero-based frames in the clip; default: 6 evenly spaced")
    result.add_argument("--clip_len", type=int, default=32)
    result.add_argument("--mask_seed", type=int, default=42)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


def main(args):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") != TRAINING_FORMAT:
        raise ValueError("Visualization needs a full video_v1 checkpoint-last.pt")
    model = AI01VideoSwinMAE(**checkpoint_model_config(state["model_config"]))
    if model.norm_pix_loss:
        raise ValueError("norm_pix_loss predictions are not absolute intensities")
    if args.z not in model.target_z:
        raise ValueError(f"Z={args.z} was not supervised; choose one of {list(model.target_z)}")
    model.load_state_dict(state["model"], strict=True)
    model.to(args.device).eval()
    spec = state["preprocessing"]
    dataset = AI01ClipValidationDataset(manifest=args.val_manifest, preprocessing=spec, clip_len=args.clip_len)
    clip = dataset[args.clip].unsqueeze(0).to(args.device)
    mask = model.make_mask(1, "cpu", torch.Generator().manual_seed(args.mask_seed)).to(args.device)
    _, composite = model.reconstruct(clip, mask)

    def gray(images):
        return ((images[0, :, args.z].float() * spec["std"] + spec["mean"]) * 255).cpu()

    original, rebuilt = gray(clip), gray(composite)
    patch = model.config.patch_size
    hidden = mask.reshape(model.grid, model.grid).repeat_interleave(patch, 0).repeat_interleave(patch, 1).cpu()
    time = original.shape[0]
    frames = args.frames or sorted({round(i * (time - 1) / 5) for i in range(6)})
    if min(frames) < 0 or max(frames) >= time:
        raise ValueError(f"This clip has frames 0..{time - 1}")
    figure = Figure(figsize=(12, 3 * len(frames)), dpi=120)
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(frames), 4, squeeze=False)
    # One intensity scale for the first three columns, so a washed-out prediction looks washed out.
    low, high = original.min().item(), max(original.max().item(), original.min().item() + 1)
    for row, frame in enumerate(frames):
        masked = original[frame].masked_fill(hidden, (low + high) / 2)
        error = (rebuilt[frame] - original[frame]).abs()
        for column, (title, image) in enumerate((("original", original[frame]), ("masked", masked),
                                                 ("reconstruction in masked area", rebuilt[frame]))):
            axes[row, column].imshow(image.numpy(), cmap="gray", vmin=low, vmax=high)
            axes[row, column].set_title(title, fontsize=9)
        axes[row, 3].imshow(error.numpy(), cmap="magma", vmin=0, vmax=max(1.0, (high - low) / 4))
        axes[row, 3].set_title(f"abs error, masked mean={error[hidden].mean():.1f}/255", fontsize=9)
        axes[row, 0].set_ylabel(dataset.clips[args.clip][frame].stem)
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle(f"{dataset.clips[args.clip][0].parent.name} | Z{args.z:02d} | mask seed {args.mask_seed}")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="png")
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main(parser().parse_args())
