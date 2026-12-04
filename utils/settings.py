"""Data locations and common command-line settings."""
from pathlib import Path

CROPS = {
    "bus": (288, 352),
    "fdst": (180, 320),
    "mall": (240, 320),
    "canteen": (144, 176),
    "classroom": (360, 640),
}

ROI_FILES = {"bus": "bus_roi.npy", "mall": "perspective_roi.npy", "canteen": "canteen_roi.npy"}


def add_data_args(parser, dataset_required):
    parser.add_argument("--dataset", choices=CROPS, required=dataset_required)
    parser.add_argument("--data-dir", type=Path, required=True, help="Root of the prepared dataset")
    parser.add_argument("--frames", type=int, help="Continuous frames per clip")
    roi = parser.add_mutually_exclusive_group()
    roi.add_argument("--roi", type=Path, help="Override the dataset's standard ROI path")
    roi.add_argument("--no-roi", action="store_true", help="Explicitly evaluate/train without an ROI")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--workers", type=int, default=4)


def resolve_roi(dataset, root, roi, no_roi):
    if no_roi:
        return None
    if roi is None and dataset in ROI_FILES:
        roi = root / ROI_FILES[dataset]
    if roi is not None and not roi.is_file():
        raise FileNotFoundError(f"Missing ROI: {roi}. Specify --roi or explicitly choose --no-roi.")
    return str(roi.resolve()) if roi else None

