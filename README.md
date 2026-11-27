# LiDAR-pointnet-classification

# PointNet for 3D Point Cloud Classification (ISPRS Vaihingen)

> **Coursework project** — completed as an exercise in a deep learning course in my M.Sc. Geodesy and Geoinformation Science at TU Berlin. The exercise framework (including the T-Net module) was provided by the course; I implemented the PointNet encoder, classification head and training setup.

A PyTorch Lightning implementation of [PointNet](https://arxiv.org/abs/1612.00593) that classifies patches of an airborne LiDAR point cloud directly from raw XYZ coordinates.

## Data

- **ISPRS Vaihingen 3D** airborne LiDAR (training and evaluation `.laz` files), 9 LAS classes such as ground, car, fence, roof, facade, shrub and high vegetation.
- Vaihingen is normally a semantic segmentation benchmark. Here it is turned into a **per-patch classification** task: each patch gets the majority-vote label of its points.
- Only **XYZ** is used as input (intensity is loaded but not fed to the network).

## Pipeline

1. **Patch generation**: the scene is cut into overlapping 10 m × 10 m patches (5 m stride) using a KD-tree; patches with fewer than 512 points are dropped.
2. **Sampling**: 1024 points per patch (with replacement if the patch is smaller).
3. **Normalisation**: shift to origin, centre to zero mean, scale to the unit sphere; small Gaussian jitter (σ = 5 cm) as augmentation during training.
4. **Spatial split**: patches are sorted by position and split 80/20 into train/validation, so overlapping neighbouring patches don't leak between the two sets.

## Model

- **Encoder**: input T-Net (3×3) → shared MLP (64, 64) → feature T-Net (64×64) → shared MLP (64, 128, 1024) → max pooling to a 1024-d global feature. Shared MLPs are 1D convolutions with kernel size 1; the symmetric max pooling makes the model invariant to point order.
- **Classification head**: fully connected 512 → 256 → 9 classes with batch norm, ReLU and dropout (0.3).
- **Training**: cross-entropy loss, AdamW (lr 1e-3, weight decay 1e-4), 30 epochs.

## Evaluation

Patch-level accuracy on the Vaihingen evaluation set, a row-normalised confusion matrix to see per-class performance, and 3D plots of sample patches.

## Run it

```bash
pip install torch lightning laspy scikit-learn pandas matplotlib
```

Set `data_dir` in the notebook to the folder holding `Vaihingen3DTraining.laz` and `Vaihingen3DEvaluation.laz`, then run all cells. A GPU is recommended.

## Possible extensions

- Rotation augmentation around the vertical axis only (gravity gives LiDAR a fixed "up").
- A segmentation head to predict per-point labels, as in the original benchmark.
- Using intensity as an extra input channel.
