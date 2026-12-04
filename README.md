# GLSCNet

Global-Local Spatiotemporal Calibration Network for Video Crowd Counting. The model takes a clip of consecutive RGB frames and predicts one crowd density map per frame. The input to the model is [T, 3, H, W] and the density output is [T, 1, Hout, Wout]. All model definitions are in models/GLSC.py.

## Install

Use Python 3.10 or later and a compatible PyTorch/torchvision pair. Install the PyTorch build for the intended CPU or GPU before installing the remaining requirements.

    python -m pip install -r requirements.txt

## Prepare data

The loader supports Bus, Canteen, Classroom, Mall, and FDST. See the [DSTI dataset instructions](https://github.com/gyx-lyw/DSTI#dataset) for the original Bus, Canteen, and Classroom download references. Use the recorded official or experimental split for the comparison you intend to report.

Each split contains images and one same-stem HDF5 file per image. Each H5 file stores an original-image-resolution, two-dimensional array named density, in units of people per pixel. Example layouts:

    bus/
      bus_roi.npy
      train/bus_00010.jpg
      train/bus_00010.h5
      val/...
      test/...

    fdst/
      train/video01/000001.jpg
      train/video01/000001.h5
      val/video02/...
      test/video03/...

FDST uses one subdirectory per video. The other datasets can use either a flat split for one continuous recording or a directory per recording. Frames are sorted by their numeric filename components. Keep the dataset's original sampling and split when evaluating a fixed checkpoint. The ROI files expected by default are bus_roi.npy, canteen_roi.npy, and perspective_roi.npy for Bus, Canteen, and Mall, respectively. Their spatial dimensions match the input images. --roi can select a different file.

Use previously validated HDF5 maps for comparisons with the paper. If only point annotations are available, the generator takes already-split images and per-frame, pixel-aligned (x,y) annotations. It supports Nx2 NPY/MAT arrays, JSON with a points list, and FDST-style JSON regions with x/y coordinates. Relative annotation paths mirror the image dataset, with the selected annotation extension. Empty frames need an empty annotation. This command writes density H5 files next to images in the prepared dataset folder:

    python preprocess_dataset/generate_h5.py --data-dir data/fdst --annotations data/fdst_points --format json --kernel legacy-knn

The generator also supports a fixed, mass-preserving Gaussian. To choose it, use --kernel fixed --sigma PIXELS. The legacy k-nearest-neighbor option uses the historical distance-based rule with sigma capped at 20 pixels. Choose the conversion verified for the training data and weights. Point coordinates and image dimensions should already agree. Use --coordinate-base 1 for one-based annotations. For MAT sidecars, use --mat-key to name the Nx2 field. The program retains the existing data split.

## Train

The following Bus example uses four frames and the standalone release trainer. It defaults to ImageNet-22K ConvNeXt-T initialization. Provide --backbone-weights for a local backbone file, or --no-pretrained for an offline random initialization smoke run.

    python train_fuse.py --dataset bus --data-dir data/bus --save-dir runs/bus --frames 4 --epochs 80 --lr 1e-4

The trainer uses a clip per batch, a shared crop and flip within each clip, AdamW, and cosine annealing. It preserves the validation checkpoint with the lowest val_MAE + 2 × val_RMSE and evaluates it after training. A run saves config.json, history.json, split_frames.json, validation_selected.json, best_val.pth, result.json, and test_per_frame.csv. On evaluation, overlapping tail frames are counted once.

Choose --dataset fdst, mall, classroom, or canteen for a different prepared dataset. Adjust --crop HEIGHT WIDTH, --epochs, --lr, and --roi to the desired run. Available GSI and other ablation implementations can be listed with --help. Archived manuscript numbers depend on the corresponding historical splits, model configuration, density files, and checkpoint. This release trainer uses a validation-selected checkpoint for its final test. Historical best-test checkpoint sweeps are a different reporting protocol.

## Test a fixed checkpoint

    python test_fuse.py --dataset bus --data-dir data/bus --checkpoint runs/bus/best_val.pth --output-dir runs/bus_retest

For a bare state_dict, pass --frames explicitly and use --architecture if the weight file is for a GSI variant. The test entry accepts both the refactored parameter names and the original GLSC parameter names. Some old wrappers contain TorchVersion metadata and require a PyTorch version with torch.serialization.safe_globals. A plain tensor state_dict is also supported. The test entry saves test_metrics.json and test_per_frame.csv. The public source archive includes the code and environment requirements. Model weights and dataset files are supplied separately.

## Model-only use

    import torch
    from models.GLSC import GLSC

    model = GLSC(pretrained=False).eval()
    clip = torch.randn(4, 3, 64, 96)
    with torch.inference_mode():
        density, _, _ = model(clip)

To change the clip length, provide the required number of contiguous frames on the first dimension. Follow the evaluation protocol associated with the checkpoint when reporting benchmark results.

