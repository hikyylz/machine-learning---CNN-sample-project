"""
cs_dataset.py  –  Exercise 5: Cityscapes patch dataset
=======================================================
Handles:
  (b) image_dims + filtering artifacts smaller than 900 pixels
  (c) Transforms: Resize 64x64 → ToTensor → Normalize

Dataset layout (flat directories, class encoded in filename):
  cityscapesExtractedResized/      → train
  cityscapesExtractedValResized/   → val
  cityscapesExtractedTestResized/  → test

  Each filename ends with _bbox_{class_id}{instance_id}.png
  Class IDs:  24 = person,  25 = rider,  26 = car
"""

import os
import struct
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# Three target classes and their Cityscapes label IDs
CATEGORIES = ['person', 'rider', 'car']
_CLASS_ID_TO_LABEL = {'24': 0, '25': 1, '26': 2}  # cityscapes id → index

# Flat directory name for each split
_SPLIT_DIRS = {
    'train': 'cityscapesExtractedResized',
    'val':   'cityscapesExtractedValResized',
    'test':  'cityscapesExtractedTestResized',
}


# ──────────────────────────────────────────────
# (b) image_dims helper
# ──────────────────────────────────────────────
def image_dims(image_path: str) -> int:
    """
    Returns the total number of pixels (width × height) for the image
    at *image_path*.  Used to filter out extraction artifacts that are
    too small to carry meaningful content.

    Fast path: reads only the 24-byte PNG header using struct (no pixel
    decoding) for a ~100× speedup over full PIL load when scanning thousands
    of files during dataset initialisation.
    """
    with open(image_path, 'rb') as f:
        header = f.read(24)
    # PNG magic: \x89PNG\r\n\x1a\n  → width/height stored at bytes 16–23
    if header[:8] == b'\x89PNG\r\n\x1a\n':
        width, height = struct.unpack('>II', header[16:24])
        return width * height
    # Fallback for JPEG / other formats (PIL header-only read, no pixel decode)
    with Image.open(image_path) as img:
        width, height = img.size
    return width * height


def _parse_class_id(filename: str):
    """
    Extracts the 2-digit Cityscapes class ID from a filename of the form:
        <city>_<frame>_<time>_leftImg8bit_bbox_<classid><instanceid>.png
    Returns the string class ID (e.g. '24', '25', '26') or None.
    """
    base = os.path.splitext(filename)[0]   # strip extension
    suffix = base.split('_bbox_')[-1]      # e.g. '26003'
    if len(suffix) >= 2:
        return suffix[:2]                  # first two digits = class ID
    return None


# ──────────────────────────────────────────────
# (c) Transform pipeline
# ──────────────────────────────────────────────
def get_transforms() -> transforms.Compose:
    """
    Returns the standard pre-processing pipeline required by the CNN:
      1. Resize to 64 × 64  – CNN expects fixed-size inputs
      2. ToTensor            – converts PIL (H×W×C, uint8 [0,255]) to
                               FloatTensor (C×H×W, [0.0, 1.0])
      3. Normalize           – zero-mean / unit-variance per channel
                               (ImageNet statistics are a solid default
                                and speed up convergence as discussed in
                                lectures on whitening / normalization)
    """
    return transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet channel means
            std=[0.229, 0.224, 0.225]     # ImageNet channel stds
        ),
    ])


# ──────────────────────────────────────────────
# Dataset class
# ──────────────────────────────────────────────
class CityscapesDataset(Dataset):
    """
    Loads the Cityscapes patch dataset from flat split directories.

    The class label is parsed from the filename suffix:
        _bbox_24xxx  → person (label 0)
        _bbox_25xxx  → rider  (label 1)
        _bbox_26xxx  → car    (label 2)

    (b) Images whose total pixel count (width × height) is below
        *min_pixels* (default 900) are silently discarded to remove
        extraction artifacts.
    """

    def __init__(
        self,
        data_dir: str,
        transform=None,
        min_pixels: int = 900,
    ):
        self.transform = transform
        self.samples: list[tuple[str, int]] = []

        if not os.path.isdir(data_dir):
            raise FileNotFoundError(
                f"Data directory not found: {data_dir}\n"
                "Please download and extract the dataset from:\n"
                "  https://omnomnom.vision.rwth-aachen.de/data/cityscapesExtracted.zip"
            )

        for fname in sorted(os.listdir(data_dir)):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            class_id = _parse_class_id(fname)
            if class_id not in _CLASS_ID_TO_LABEL:
                continue  # unknown class → skip

            fpath = os.path.join(data_dir, fname)

            # (b) Threshold: discard images smaller than min_pixels
            if image_dims(fpath) < min_pixels:
                continue

            label = _CLASS_ID_TO_LABEL[class_id]
            self.samples.append((fpath, label))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No valid images found in {data_dir}. "
                "Check the directory contains _bbox_24/25/26 PNG files."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


# ──────────────────────────────────────────────
# Convenience factory
# ──────────────────────────────────────────────
def get_dataset(
    base_dir: str,
    split: str = 'train',
    min_pixels: int = 900,
) -> CityscapesDataset:
    """
    Returns a CityscapesDataset for the requested split.

    Args:
        base_dir   : folder that contains cityscapesExtractedResized/ etc.
        split      : 'train', 'val', or 'test'
        min_pixels : minimum pixel count threshold (b)
    """
    dir_name = _SPLIT_DIRS[split]
    data_dir = os.path.join(base_dir, dir_name)
    return CityscapesDataset(
        data_dir=data_dir,
        transform=get_transforms(),
        min_pixels=min_pixels,
    )
