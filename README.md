# CNN Sample Project (Cityscapes Patch Classification)

This project trains a 3-class image classification model using small image patches extracted from Cityscapes:

- `person`
- `rider`
- `car`

The model is a simple CNN written in PyTorch. During training, validation performance is tracked, the best model is saved, and test accuracy + a confusion matrix are produced.

## Folder / dataset layout

The code expects the dataset folders to exist in the project root with these names:

- `cityscapesExtractedResized/` (train)
- `cityscapesExtractedValResized/` (val)
- `cityscapesExtractedTestResized/` (test)

Note: The dataset is large, so it is recommended not to push it to GitHub (it is already listed in `.gitignore`). If the dataset is missing, the code will raise an error at startup.

## Installation

```bash
pip install -r requirements.txt
```

## Run

If the dataset folders are in the project root:

```bash
python main.py
```

If the dataset is in another directory:

```bash
python main.py --data "/path/to/dataset_root"
```

The `--data` argument must point to the root directory that contains `cityscapesExtractedResized/` etc.

## Outputs

Typical outputs after running:

- `best_model.pth`: model weights saved when validation accuracy improves
- `runs/cnn_experiment/`: TensorBoard logs (loss/accuracy)
- `confusion_matrix.png`: confusion matrix image (if matplotlib is installed)

For TensorBoard:

```bash
tensorboard --logdir runs/cnn_experiment
```

## Files (quick overview)

- `cs_dataset.py`: dataset loading + transforms (64×64 resize, normalization) + small artifact filtering
- `network.py`: CNN architecture (Conv/ReLU/Pool blocks + fully connected layers)
- `main.py`: train/val/test pipeline, early stopping, confusion matrix, TensorBoard logging

## Notes

- This repo is typically for a school assignment submission; datasets, training logs, and model files may be excluded from GitHub (see `.gitignore`).
- Dataset source (also shown in the code error message): https://omnomnom.vision.rwth-aachen.de/data/cityscapesExtracted.zip
