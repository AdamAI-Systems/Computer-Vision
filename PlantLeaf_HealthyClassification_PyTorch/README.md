# zzza — Plant Leaf Classification (Healthy Plants) using PyTorch CNN

## Overview
This project trains a **PyTorch CNN** to classify **plant leaf images** into multiple crop classes. It is implemented as a **Google Colab notebook**:

- `تصنيف_الاوراق_النباتية.ipynb`

The notebook focuses on:
- Preparing a dataset stored in **Google Drive**.
- Handling **class imbalance** using **weighted CrossEntropyLoss**.
- Training a small CNN (`LeafCNN`) and logging runs to **Weights & Biases (wandb)**.

## Contents
- `تصنيف_الاوراق_النباتية.ipynb` — main notebook (data prep + training).

## Dataset
- **Expected location (Google Drive, Colab path):**
  - Source images: `/content/drive/MyDrive/Plant_Project/healthy_plants`
  - Train split output: `/content/drive/MyDrive/Plant_Project/train`
  - Val split output: `/content/drive/MyDrive/Plant_Project/val`

- **Classes (12)** shown in the notebook:
  - `Apple`
  - `Blueberry`
  - `Cherry_(including_sour)`
  - `Corn_(maize)`
  - `Grape`
  - `Peach`
  - `Pepper,_bell`
  - `Potato`
  - `Raspberry`
  - `Soybean`
  - `Strawberry`
  - `Tomato`

## Data preparation
- Counts images per class (to show imbalance).
- Splits each class into:
  - **80% train**
  - **20% validation**
- Uses file copying into `train/` and `val/` folders.

### Transforms / augmentation
- Train transforms include:
  - `Resize(224,224)`
  - `RandomHorizontalFlip`, `RandomRotation(20)`
  - (In an earlier cell: `RandomResizedCrop`, `ColorJitter`, `Normalize`)
- Validation transforms:
  - `Resize(224,224)`
  - `ToTensor()`

## Model
`LeafCNN` is a small CNN:
- `Conv2d(3->32)` + ReLU + MaxPool
- `Conv2d(32->64)` + ReLU + MaxPool
- Flatten
- FC: `64 * 56 * 56 -> 256 -> num_classes`

## Training
- Device: GPU if available.
- Loss: **Weighted CrossEntropyLoss** using inverse-frequency class weights.
- Optimizer: `Adam(lr=0.001)`
- Training loop computes:
  - Train loss
  - Validation loss
  - Validation accuracy
- **Early stopping** logic based on `val_loss` (patience = 5 epochs without improvement).
- Saves best model to Google Drive:
  - `/content/drive/MyDrive/best_leaf_model.pth`

## Experiment tracking (wandb)
Notebook uses `wandb`:
- `wandb.login()`
- `wandb.init(project="plant-leaf-classification", ...)`
- Logs batch/epoch metrics (`train_loss`, `val_loss`, `val_acc`).

## How to run (fast)
1. Open `تصنيف_الاوراق_النباتية.ipynb` in Google Colab.
2. Mount Drive.
3. Ensure images exist under:
   - `/content/drive/MyDrive/Plant_Project/healthy_plants/<ClassName>/*.jpg`
4. Run the split cell to create `train/` and `val/`.
5. Run training cells.
6. Best model will be saved as:
   - `/content/drive/MyDrive/best_leaf_model.pth`

## Notes
- Paths are **Colab/Drive-specific**; local execution needs path changes.
- Dataset copy-based split can consume drive space (duplicates images).

## Suggested clearer folder names
- `PlantLeaf_HealthyClassification_PyTorch`
- `Plant_Project_LeafCNN_12Classes`
- `Leaf_Dataset_Classifier_WandB`
