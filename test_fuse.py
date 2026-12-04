"""Test a single fixed GLSC checkpoint and export predictions for every test frame."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.crowd_sh import make_dataset
from models.GLSC import EXPERIMENTS, load_legacy_checkpoint
from utils.engine import build_model, evaluate, file_hash, write_json
from utils.settings import CROPS, add_data_args, resolve_roi


def read_weights(path):
    # Older training jobs store torch.__version__ as TorchVersion in the metadata.
    allowlist = getattr(torch.serialization, "safe_globals", None)
    legacy_metadata = allowlist([torch.torch_version.TorchVersion]) if allowlist else nullcontext()
    with legacy_metadata:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a state_dict or a training checkpoint")
    state = next((checkpoint[k] for k in ("model_state_dict","state_dict","model") if k in checkpoint), checkpoint)
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Checkpoint does not contain a model state_dict")
    if all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k,v in state.items()}
    return checkpoint, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser, dataset_required=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--architecture", choices=EXPERIMENTS, help="Architecture override for a bare state_dict")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 0 or args.cpu_threads < 1:
        parser.error("Invalid worker or thread count")

    saved, state = read_weights(args.checkpoint)
    saved_cfg = saved.get("config") or {}
    dataset = args.dataset or saved_cfg.get("dataset")
    if dataset not in CROPS:
        parser.error("Specify --dataset when there is no supported dataset in the checkpoint")
    frames = args.frames if args.frames is not None else saved_cfg.get("frames")
    if not isinstance(frames,int) or frames < 1:
        parser.error("Specify --frames when testing a checkpoint without its clip length")
    variant = saved_cfg.get("architecture", saved_cfg.get("experiment"))
    variant = {"full":"GSI_full","no_temporal":"A3_no_temporal"}.get(variant,variant)
    architecture = args.architecture or variant or "GSI_full"
    if architecture not in EXPERIMENTS:
        parser.error("Unsupported architecture for the checkpoint")
    roi_path = resolve_roi(dataset,args.data_dir,args.roi,args.no_roi)
    cfg = dict(dataset=dataset, data_dir=str(args.data_dir.resolve()), frames=frames,
               actual_roi=roi_path, architecture=architecture)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type=="cuda":
        torch.cuda.set_device(device)
    model = build_model(cfg)
    legacy_roots = ("ConvNeXt.", "Seabranch2.", "Seabranch4.")
    if any(k.startswith(legacy_roots) for k in state):
        _, removed = load_legacy_checkpoint(model,state,strict=True)
    else:
        model.load_state_dict(state,strict=True)
        removed=[]
    model.to(device)
    split = make_dataset(cfg,"test")
    roi = np.load(roi_path,allow_pickle=False) if roi_path else None
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("Choose an empty test output directory")
    loader = DataLoader(split,batch_size=1,shuffle=False,num_workers=args.workers,pin_memory=device.type=="cuda")
    scores = evaluate(model,loader,split,device,roi,args.output_dir/"test_per_frame.csv")
    write_json(args.output_dir/"test_metrics.json",dict(**scores,**cfg,checkpoint=str(args.checkpoint.resolve()),
               checkpoint_sha256=file_hash(args.checkpoint),epoch=saved.get("epoch"),removed_unused_legacy_keys=removed))
    print(f"MAE={scores['mae']:.6f} RMSE={scores['rmse']:.6f} frames={scores['frames']}")


if __name__ == "__main__":
    main()

