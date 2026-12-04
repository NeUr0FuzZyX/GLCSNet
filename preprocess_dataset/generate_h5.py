"""Generate per-frame HDF5 density maps from aligned point annotations."""
import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.spatial import cKDTree


def load_points(path, mat_key):
    if path.suffix == ".npy":
        points = np.load(path,allow_pickle=False)
    elif path.suffix == ".mat":
        points = loadmat(path)[mat_key]
    else:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(obj,list):
            points = obj
        elif "points" in obj:
            points = obj["points"]
        else:
            if "regions" in obj:
                picture = obj
            else:
                (picture,) = obj.values()
            regions = picture["regions"]
            entries = regions.values() if isinstance(regions,dict) else regions
            points = [(r["shape_attributes"]["x"],r["shape_attributes"]["y"]) for r in entries]
    points = np.asarray(points,dtype=np.float64)
    if points.size == 0:
        return np.empty((0,2))
    points = np.atleast_2d(points)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(f"{path}: expected finite Nx2 point coordinates (x,y)")
    return points


def get_density(points, hw, kernel, sigma):
    height,width = hw
    if not ((points >= 0) & (points < [width,height])).all():
        raise ValueError("Point outside image; verify raster size and coordinate origin")
    if kernel == "legacy-knn" and len(points) > 1:
        distance = cKDTree(points).query(points,k=4)[0]
        sigmas = np.minimum(20.,0.1*distance[:,1:].sum(axis=1))
    elif kernel == "legacy-knn":
        sigmas = np.full(len(points),0.5)
    else:
        sigmas = np.full(len(points),sigma)

    density = np.zeros(hw,dtype=np.float32)
    for (x,y),width_px in zip(points.astype(int),sigmas):
        radius = int(4*width_px+0.5)
        if radius==0:
            density[y,x]+=1.
            continue
        positions = np.arange(-radius,radius+1,dtype=np.float64)
        weights = np.exp(-0.5*np.square(positions/width_px))
        weights /= weights.sum()
        low_x,high_x = max(0,x-radius),min(width,x+radius+1)
        low_y,high_y = max(0,y-radius),min(height,y+radius+1)
        wx = weights[low_x-x+radius:high_x-x+radius]
        wy = weights[low_y-y+radius:high_y-y+radius]
        patch = np.outer(wy,wx)
        if kernel=="fixed":
            patch /= patch.sum()
        density[low_y:high_y,low_x:high_x] += patch
    if kernel=="legacy-knn":
        np.clip(density,0.,1.,out=density)
    return density


def generate(args):
    root = args.data_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    labels = args.annotations.resolve() if args.annotations else root
    suffixes = {".jpg",".jpeg",".png"}
    tasks = []
    for split in args.splits:
        folder = root / split
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        images = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)
        if not images:
            raise ValueError(f"No images in {folder}")
        for image in images:
            target = image.with_suffix(".h5")
            ann = (labels/image.relative_to(root)).with_suffix("." + args.format)
            tasks.append((image,target,ann))
    if len({t for _,t,_ in tasks}) != len(tasks):
        raise ValueError("Two images map to the same H5")
    written,skipped=0,0
    for image,target,ann in tasks:
        if target.exists() and args.skip_existing:
            skipped+=1
        elif target.exists():
            raise FileExistsError(f"{target}. To retain existing maps, use --skip-existing.")
        elif not ann.is_file():
            raise FileNotFoundError(ann)
    for image,target,ann in tasks:
        if target.exists():
            continue
        with Image.open(image) as rgb:
            width,height = rgb.size
        points = load_points(ann,args.mat_key)-args.coordinate_base
        try:
            density = get_density(points,(height,width),args.kernel,args.sigma)
        except ValueError as error:
            raise ValueError(f"{ann}: {error}") from error
        with NamedTemporaryFile(dir=target.parent,suffix=".h5.tmp",delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with h5py.File(pending,"w") as file:
                file.create_dataset("density",data=density)
                file.attrs["kernel"] = args.kernel
                file.attrs["points"] = len(points)
                if args.kernel=="fixed":
                    file.attrs["sigma_px"] = args.sigma
            if target.exists():
                raise FileExistsError(target)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
        written+=1
    print(f"Generated {written} density maps; retained {skipped} existing maps.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True,help="Root containing already split image folders")
    parser.add_argument("--annotations",type=Path,help="Root of annotation files with paths mirroring --data-dir")
    parser.add_argument("--format",choices=["npy","json","mat"],default="npy")
    parser.add_argument("--mat-key",default="points",help="Field containing Nx2 coordinates in each MAT file")
    parser.add_argument("--coordinate-base",type=int,choices=[0,1],default=0)
    parser.add_argument("--kernel",choices=["fixed","legacy-knn"],required=True)
    parser.add_argument("--sigma",type=float,help="Gaussian standard deviation in pixels for --kernel fixed")
    parser.add_argument("--splits",nargs="+",choices=["train","val","test"],default=["train","val","test"])
    parser.add_argument("--skip-existing",action="store_true")
    args = parser.parse_args()
    if args.kernel=="fixed" and (args.sigma is None or args.sigma<=0 or not math.isfinite(args.sigma)):
        parser.error("--kernel fixed requires a finite positive --sigma")
    if len(set(args.splits)) != len(args.splits):
        parser.error("Give each split only once")
    generate(args)


if __name__ == "__main__":
    main()

