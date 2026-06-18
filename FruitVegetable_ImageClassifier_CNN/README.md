# zzzz — Fruits & Vegetables Classification Using CNN

## Overview
This project is a **multi-class image classification** task that trains a **CNN (custom Inception-like architecture)** to classify **fruits and vegetables**.

Work is implemented in a single Google Colab notebook:
- `Fruits_and_Vegtables_classfication_Using_CNN.ipynb`

A PDF report is included:
- `تصنيف_الفواكه_والخضروات_بالشبكات_العصبية.pdf`

## Folder contents
- `Fruits_and_Vegtables_classfication_Using_CNN.ipynb`
  - Main notebook: downloads data, builds CNN, trains, and evaluates.
- `تصنيف_الفواكه_والخضروات_بالشبكات_العصبية.pdf`
  - Project/report document.
- `اعضاء المجموعة.txt`
  - Team members list.

## Dataset
- **Source**: Kaggle dataset
  - `kritikseth/fruit-and-vegetable-image-recognition`
  - Downloaded via `opendatasets` (will prompt for Kaggle username/key in Colab).
- **Expected structure** (created by Kaggle zip):
  - `train/`
  - `validation/`
  - `test/`
- **Classes**: 36 (as printed in the notebook), e.g. `apple`, `banana`, `carrot`, `tomato`, etc.

## Approach (model + training)
### Preprocessing
- Images resized to `100x100`.
- Two loading approaches appear in the notebook:
  - `tf.keras.utils.image_dataset_from_directory` (TensorFlow datasets)
  - `ImageDataGenerator.flow_from_directory` (Keras generators)
- Training generator uses augmentation:
  - rescale `1/255`
  - zoom, width/height shift

### Model
The notebook defines `create_conv()` which builds a custom CNN with:
- Early convolution + batch norm + ReLU
- Multi-branch conv blocks (3x3, 5x5, 7x7, 11x11) مشابه لفكرة Inception
- Concatenations + BatchNorm
- AveragePooling + Fully Connected layers
- Output layer: `Dense(36, softmax)`

### Training
- Optimizer: `Adam(learning_rate=1e-4)`
- Loss: `CategoricalCrossentropy`
- Metrics: `accuracy`
- Callbacks:
  - `ReduceLROnPlateau` on `val_loss`
  - `EarlyStopping` on `val_accuracy` with `restore_best_weights=True`
- Notebook trains up to `100` epochs (stops early if no improvement).

## Evaluation
The notebook imports evaluation utilities and typically includes:
- Confusion Matrix
- Classification Report

(If you want, I can quickly skim the remaining notebook cells to confirm the exact evaluation + whether the model is saved to disk.)

## How to run (fast)
This project is written for **Google Colab**.

1. Open `Fruits_and_Vegtables_classfication_Using_CNN.ipynb` in Colab.
2. Run the install cell (TensorFlow 2.18 + compatibility setting):
   - Sets `TF_USE_LEGACY_KERAS=1`.
3. Run dataset download cell:
   - Downloads to `'/content/drive/MyDrive/Fruits_Project'`.
4. Run training cells (model build + `fit`).

## Notes / caveats
- **Kaggle credentials required**: `opendatasets` will ask for Kaggle username/key in runtime.
- **Colab/Drive paths**: paths are hard-coded to Google Drive (`/content/drive/...`). For local execution you must change `base_path`.
- **TensorFlow/Keras compatibility**: the notebook explicitly sets legacy Keras mode (`TF_USE_LEGACY_KERAS=1`).

## Suggested clearer folder names
- `FruitsVeg_CNN_Classification`
- `FruitVegetable_ImageClassifier_CNN`
- `Kaggle_FruitVeg_Recognition_TF`
