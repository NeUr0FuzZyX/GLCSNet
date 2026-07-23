# GLCSNet

Official implementation of **"GLCSNet: Global-Local Calibration Spatiotemporal Network for Video Crowd Counting"**.

## Dataset

- FDST
- HT21
- Mall
- UCSD
- DroneCrowd

Please download the datasets from their official sources and preprocess them to generate ground-truth density maps before training.

## Install dependencies

torch >= 2.0, torchvision, opencv-python, numpy, scipy, timm, einops, etc.

## Take FDST dataset for example:

1. Download the FDST dataset.

2. Preprocess the dataset to generate ground-truth density maps.

```shell
python generate_h5.py
```

3. Organize the dataset as follows:

```shell
FDST/
├── train/
│   ├── ground_truth/
│   │   ├── xxx.h5
│   │   ├── ...
│   └── images/
│       ├── xxx.jpg
│       ├── ...
├── val/
│   ├── ground_truth/
│   └── images/
├── test/
│   ├── ground_truth/
│   └── images/
└── roi.npy
```

4. Train GLCSNet.

```bash
python train.py --data-dir (dataset path) --roi-path (roi path)
```

5. Evaluate GLCSNet.

```bash
python test.py --data-dir (dataset path) --roi-path (roi path) --resume (checkpoint path)
```
