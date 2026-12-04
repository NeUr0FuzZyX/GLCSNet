# GLSCNet

Official implementation of **"Global-Local Spatiotemporal Calibration Network for Video Crowd Counting" (GLSCNet)**.

## Dataset

- Bus: [BaiduNetDisk](https://pan.baidu.com/s/1FR7PMrdhpNB2OgkY_QbbDw?pwd=ir6n) (pwd: ir6n)
- Canteen: [BaiduNetDisk](https://pan.baidu.com/s/18XtesjJTBolXMwHZFoazVw?pwd=yi7b) (pwd: yi7b)
- Classroom: [BaiduNetDisk](https://pan.baidu.com/s/1ZbD3aLNuu7syw86a7UQe-g?pwd=z3q8) (pwd: z3q8)

## Model Weights

The model checkpoint for GLSC on the FDST dataset is available below.

- **File:** `FDST_weight.pth`
- **Download:** [Baidu Netdisk](https://pan.baidu.com/s/1Dk3YWRRzsvhdCqrE9yPclA?pwd=k2p7)


## Install dependencies

```bash
pip install -r requirements.txt
```

## Train and test on Bus

1. Download Bus and arrange the training, validation, and test splits as follows. Store each density map alongside its image with the same filename stem.

   ```text
   Bus/
   ├── train/
   │   ├── 000010.jpg
   │   └── 000010.h5
   ├── val/
   ├── test/
   └── bus_roi.npy
   ```

2. If density maps are missing, generate them from per-image NPY point annotations. The annotation directory mirrors the image paths within `Bus/`.

   ```bash
   python preprocess_dataset/generate_h5.py --data-dir Bus --annotations Bus_points --kernel legacy-knn --skip-existing
   ```

3. Train.

   ```bash
   python train_fuse.py --dataset bus --data-dir Bus --frames 4 --save-dir runs/bus
   ```

4. Test.

   ```bash
   python test_fuse.py --dataset bus --data-dir Bus --checkpoint runs/bus/best_val.pth --output-dir runs/bus_test
   ```
