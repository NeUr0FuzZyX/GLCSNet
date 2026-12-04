"""GLSC training and fixed-checkpoint evaluation."""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time

SELECTION = "global minimum of val_mae + 2 * val_rmse; earliest epoch on a tie"


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_worker(worker_id):
    import numpy as np
    import torch
    value = torch.initial_seed() % 2**32
    random.seed(value)
    np.random.seed(value)


def build_model(config, training=False):
    from models.GLSC import GLSCNet
    return GLSCNet(experiment=config["architecture"], frames=config["frames"],
                   pretrained=training and config["initialization"] != "scratch",
                   custom_ckpt_path=config.get("backbone_weights") if training else None)


def evaluate(model, loader, dataset, device, roi, csv_path=None):
    import cv2
    import numpy as np
    import torch
    model.eval()
    rows = {}
    with torch.inference_mode():
        for clip_index, (images, counts, indices) in enumerate(loader):
            output = model(images.squeeze(0).to(device, non_blocking=True))[0]
            if output.ndim != 4 or output.shape[:2] != (indices.shape[1], 1):
                raise ValueError(f"Expected one density map per frame, got {tuple(output.shape)}")
            if roi is not None:
                mask = cv2.resize(roi, (output.shape[-1], output.shape[-2]))
                output = output * torch.as_tensor(mask, device=device, dtype=output.dtype)
            predictions = output.flatten(1).sum(1).cpu().tolist()
            for idx, prediction, truth in zip(indices[0].tolist(), predictions, counts[0].tolist()):
                if idx not in rows:
                    rows[idx] = dict(**dataset.records[idx], clip_index=clip_index,
                                     prediction=prediction, ground_truth=truth)
    if rows.keys() != set(range(len(dataset.im_list))):
        raise ValueError("Incomplete frame coverage")
    ordered = [rows[i] for i in range(len(rows))]
    err = np.asarray([r["prediction"] - r["ground_truth"] for r in ordered], dtype=np.float64)
    if not np.isfinite(err).all():
        raise FloatingPointError("Nonfinite prediction or ground truth")
    if csv_path:
        tmp = csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(ordered[0]))
            writer.writeheader()
            writer.writerows(ordered)
        tmp.replace(csv_path)
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "frames": len(ordered), "videos": len({r["video_id"] for r in ordered})}


def train_job(cfg, job):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from datasets.crowd_sh import make_dataset
    torch.set_num_threads(cfg["cpu_threads"])
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    datasets = {s: make_dataset(cfg, s) for s in ("train", "val", "test")}
    frame_lists = {s: d.records for s, d in datasets.items()}
    write_json(job / "split_frames.json", frame_lists)
    roi = np.load(cfg["actual_roi"], allow_pickle=False) if cfg["actual_roi"] else None
    model = build_model(cfg, training=True).to(device)
    cfg.update(parameters=sum(p.numel() for p in model.parameters()), torch_version=str(torch.__version__),
               gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
               dataset_frames={s: len(d.records) for s, d in datasets.items()})
    write_json(job / "config.json", cfg)
    common = dict(batch_size=1, num_workers=cfg["num_workers"], pin_memory=device.type == "cuda",
                  persistent_workers=cfg["num_workers"] > 0)
    loader = DataLoader(datasets["train"], shuffle=True, worker_init_fn=seed_worker,
                        generator=torch.Generator().manual_seed(seed), **common)
    val_loader = DataLoader(datasets["val"], shuffle=False, **common)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg["epochs"])
    global_best = math.inf
    history = []
    best_path = job / "best_val.pth"
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.monotonic()
        model.train()
        total = 0.0
        for images, targets, _, mask in loader:
            images = images.squeeze(0).to(device, non_blocking=True)
            targets = targets.squeeze(0).to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).reshape(1, 1, *mask.shape[-2:])
            prediction = model(images)[0]
            if prediction.shape != targets.shape:
                raise ValueError(f"Density shape {tuple(prediction.shape)} vs target {tuple(targets.shape)}")
            loss = torch.nn.functional.mse_loss(prediction * mask, targets, reduction="sum") / images.shape[0]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += loss.item()
        lr = optim.param_groups[0]["lr"]
        scheduler.step()
        val = evaluate(model, val_loader, datasets["val"], device, roi)
        score = val["mae"] + 2 * val["rmse"]
        if (epoch - 1) % cfg["save_interval"] == 0:
            block_best = math.inf
        block_improved = score < block_best
        block_best = min(block_best, score)
        block = (epoch - 1) // cfg["save_interval"] + 1
        history.append(dict(epoch=epoch, block=block, lr=lr, train_loss=total / len(loader),
                            val_mae=val["mae"], val_rmse=val["rmse"], val_score=score,
                            block_improved=block_improved, global_improved=score < global_best,
                            seconds=time.monotonic() - start))
        write_json(job / "history.json", history)
        if score < global_best:
            global_best = score
            selected = dict(epoch=epoch, block=block, score=score, **val,
                            checkpoint="best_val.pth", selection_rule=SELECTION)
            tmp = best_path.with_suffix(".pth.tmp")
            torch.save(dict(model=model.state_dict(), epoch=epoch, validation=val,
                            block=block, selection_score=score, config=cfg), tmp)
            tmp.replace(best_path)
            write_json(job / "validation_selected.json", selected)
        print(f"{cfg['dataset']}/{cfg['model']} seed={seed} epoch={epoch}/{cfg['epochs']} "
              f"val MAE={val['mae']:.6f} RMSE={val['rmse']:.6f}", flush=True)
    del optim, scheduler, val_loader, loader, prediction, loss
    if device.type == "cuda":
        torch.cuda.empty_cache()
    saved = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    test_loader = DataLoader(datasets["test"], shuffle=False, **common)
    test = evaluate(model, test_loader, datasets["test"], device, roi, job / "test_per_frame.csv")
    artifact_hashes = {name: file_hash(job / name) for name in
                       ("config.json", "best_val.pth", "validation_selected.json", "test_per_frame.csv",
                        "history.json", "split_frames.json")}
    write_json(job / "result.json", {"status": "complete", "dataset": cfg["dataset"],
               "model": cfg["model"], "seed": seed, "validation_selected": selected,
               "test": test, "artifacts_sha256": artifact_hashes})

