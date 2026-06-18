# zend — Landmark Recognition (PyTorch + Streamlit)

## Overview
This project implements an **archaeological landmark recognition** system:
- Train a CNN-based image classifier (PyTorch + torchvision backbones like **VGG19** / **ResNet50**).
- Run inference either:
  - From the terminal (`predict_landmark.py`), or
  - Via a **Streamlit web app** (`app.py`).

A PDF document is included:
- `تشريح_نظام_التعرف_على_المعالم_الأثرية.pdf`

## Folder contents
- `train_landmark_pro.py`
  - Training script + central `get_config()`.
- `landmark_components.py`
  - `LandmarkDataset` + `LandmarkModel` definitions.
- `predict_landmark.py`
  - Console inference script.
- `app.py`
  - Streamlit UI for image upload and prediction.
- `اعضاء الفريق.txt`

## Dataset format (expected)
The code expects a dataset root directory (`config['paths']['data_root']`) with a structure like:

- `archive/`
  - `train/`
    - `images/` (image files: jpg/jpeg/png)
    - `labelTxt/` (one `.txt` per image with class name inside)
  - `valid/` (optional)
    - `images/`
    - `labelTxt/`
  - `test/`
    - `images/`
    - `labelTxt/`

### How labels are read
`LandmarkDataset` reads the matching text file `labelTxt/<image_stem>.txt` and tries to extract the class name from the text.

- If a label file is missing / unknown, it falls back to class index `0` (to avoid crashing).
- For validation/test, the dataset can be constructed with the **training class list** to keep the mapping consistent.

## Model
Implemented in `LandmarkModel`:
- **VGG19** option:
  - Uses `torchvision.models.vgg19`.
  - Freezes `features` layers when pretrained.
  - Replaces the classifier with a custom head ending with `Linear(..., num_classes)`.
- **ResNet50** option:
  - Uses `torchvision.models.resnet50`.
  - Replaces `fc` with `Linear(num_ftrs, num_classes)`.

## Training (train_landmark_pro.py)
### Configuration
`get_config()` contains the main settings:
- `model_params.backbone`: `vgg19`
- `model_params.pretrained`: `True`
- `training.epochs`: `50`
- `training.batch_size`: `32`
- `training.learning_rate`: `1e-4`
- `training.weight_decay`: `1e-4`
- `training.device`: `cuda` if available

Important: `data_root` and `save_dir` are currently hard-coded to a local Windows path like:
- `f:/.../archive`
- `f:/.../models`

You will likely need to change these paths to match your machine.

### Training loop
- Loads train split.
- Loads validation split; if `valid` is missing it falls back to `test`.
- Loss: `CrossEntropyLoss`
- Optimizer: `Adam`
- Scheduler: `StepLR(step_size=7, gamma=0.1)`
- Saves best model by validation accuracy:
  - `best_landmark_model.pth`
- Also saves:
  - `final_landmark_model.pth`

## Inference
### 1) Console prediction
File: `predict_landmark.py`
- Loads `best_landmark_model.pth`
- Prompts you to enter an image path
- Prints top-1 prediction + top-3 probabilities

### 2) Streamlit web app
File: `app.py`
- Upload image (jpg/png)
- Shows top-1 class and confidence
- Shows a bar chart for top-5 predictions

Note: `app.py` tries to handle mismatched weight keys by adding a `backbone.` prefix for some keys when loading.

## How to run (quick)
### Train
- Run `train_landmark_pro.py` after updating `get_config().paths.data_root` and `save_dir`.

### Predict (console)
- Run `predict_landmark.py` and provide an image path.

### Run Streamlit UI
- Run `streamlit run app.py`.

## Notes / caveats
- **Hard-coded Windows paths** in `get_config()` must be changed.
- **Dataset labeling heuristic**: `_parse_txt_file()` uses a simple parsing strategy; ensure your label text files contain a clear class token.
- **Weights file required for app**: Streamlit app will error if `best_landmark_model.pth` is missing.

## Suggested clearer folder names
- `LandmarkRecognition_Streamlit_PyTorch`
- `Archaeological_Landmark_Classifier`
- `Landmark_Recognition_VGG19_ResNet50`
