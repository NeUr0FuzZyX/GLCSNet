"""Train GLSC, retain the validation-selected checkpoint, and evaluate it once."""
import argparse
import math
import os
from pathlib import Path

from models.GLSC import EXPERIMENTS
from utils.engine import SELECTION, file_hash, train_job
from utils.settings import CROPS, add_data_args, resolve_roi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser, dataset_required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--architecture", choices=EXPERIMENTS, default="GSI_full")
    parser.add_argument("--crop", nargs=2, type=int, metavar=("HEIGHT","WIDTH"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--cpu-threads", type=int, default=2)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--backbone-weights", type=Path, help="Local ConvNeXt-T ImageNet-22K initialization")
    initialization.add_argument("--no-pretrained", action="store_true", help="Use random initialization")
    args = parser.parse_args()

    frames = 4 if args.frames is None else args.frames
    height, width = args.crop or CROPS[args.dataset]
    if (min(args.epochs, args.block_size, frames, args.cpu_threads) < 1 or
            min(height,width) < 32 or args.workers < 0 or not 0 <= args.seed < 2**32 or
            not math.isfinite(args.lr) or args.lr <= 0 or
            not math.isfinite(args.weight_decay) or args.weight_decay < 0):
        parser.error("Invalid training settings")
    if args.backbone_weights and not args.backbone_weights.is_file():
        parser.error(f"Missing backbone weight file: {args.backbone_weights}")
    data = args.data_dir.resolve()
    roi = resolve_roi(args.dataset, data, args.roi, args.no_roi)
    job = args.save_dir.resolve()
    job.mkdir(parents=True, exist_ok=True)
    if any(job.iterdir()):
        parser.error("Choose an empty run directory")
    weights = args.backbone_weights
    cfg = dict(
        dataset=args.dataset, data_dir=str(data), actual_roi=roi, architecture=args.architecture,
        model="GLSC", frames=frames, crop_height=height, crop_width=width, epochs=args.epochs,
        lr=args.lr, weight_decay=args.weight_decay, seed=args.seed, save_interval=args.block_size,
        cpu_threads=args.cpu_threads, num_workers=args.workers, device=args.device,
        initialization="scratch" if args.no_pretrained else "convnext-tiny-22k",
        backbone_weights=str(weights.resolve()) if weights else None,
        backbone_sha256=file_hash(weights) if weights else None, selection_rule=SELECTION,
    )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    train_job(cfg,job)


if __name__ == "__main__":
    main()

