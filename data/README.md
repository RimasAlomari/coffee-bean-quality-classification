# Dataset: USK-Coffee

The dataset is **not stored in this repository**. It contains 8,000 images, and its redistribution license has not been verified.

## Contents

- 8,000 RGB images of green Arabica coffee beans (256 × 256 px)
- 4 balanced classes: `defect`, `longberry`, `peaberry`, `premium` (2,000 images each)
- Pre-split into train / val / test (60% / 20% / 20%)

## Source used by the team

The team used a copy of USK-Coffee stored in Google Drive (already split into `train`, `val` and `test`):
https://drive.google.com/drive/folders/1svKDvDBaE31cHDTU0ESgfsgzVvgb7oPy

Check the original USK-Coffee publication for license and citation terms before redistributing the images.

## Expected folder layout

```
USK-Coffee/
├── train/
│   ├── defect/      # 1,200 images
│   ├── longberry/   # 1,200 images
│   ├── peaberry/    # 1,200 images
│   └── premium/     # 1,200 images
├── val/
│   ├── defect/      # 400 images
│   ├── longberry/   # 400 images
│   ├── peaberry/    # 400 images
│   └── premium/     # 400 images
└── test/
    ├── defect/      # 400 images
    ├── longberry/   # 400 images
    ├── peaberry/    # 400 images
    └── premium/     # 400 images
```

## Where to put it

- **Google Colab:** `/content/drive/MyDrive/USK-Coffee` (the path used in the notebook).
- **Local run:** anywhere, for example `data/USK-Coffee/`, then set `base_dir` in your working copy of the notebook to that path. `data/USK-Coffee/` is git-ignored.
