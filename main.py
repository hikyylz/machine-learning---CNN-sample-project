"""
main.py  –  Exercise 5: Training, Validation, Test & Confusion Matrix
======================================================================
Implements:
  (i)  Training loop  –  forward → loss → backward → SGD weight update
  (j)  val()          –  validation accuracy + early stopping / best-model save
  (k)  test()         –  test accuracy + confusion matrix
  (a)  TensorBoard    –  loss & accuracy curves logged each epoch
"""

import os
import copy
import argparse

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from cs_dataset import get_dataset, CATEGORIES
from network import CNN

# ──────────────────────────────────────────────────────────────────────────────
# Hyper-parameters  (easy to override via CLI – see bottom of file)
# ──────────────────────────────────────────────────────────────────────────────
DATA_ROOT    = '.'   # folder containing cityscapesExtractedResized/ etc.
BATCH_SIZE   = 64
LR           = 0.01
MOMENTUM     = 0.9
NUM_EPOCHS   = 30
PATIENCE     = 5        # early-stopping patience (epochs without improvement)
NUM_WORKERS  = 0        # set > 0 if your OS supports forking in DataLoader
MODEL_PATH   = 'best_model.pth'
LOG_DIR      = 'runs/cnn_experiment'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ──────────────────────────────────────────────────────────────────────────────
# (j)  Validation
# ──────────────────────────────────────────────────────────────────────────────
def val(model: CNN, val_loader: DataLoader) -> tuple[float, float]:
    """
    Computes accuracy and average cross-entropy loss on the validation set.

    Returns
    -------
    (accuracy, avg_loss) : both floats
    """
    model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            loss, logits   = model(images, labels)

            total_loss += loss.item()
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)

    accuracy = correct / total if total > 0 else 0.0
    avg_loss = total_loss / len(val_loader)
    return accuracy, avg_loss


# ──────────────────────────────────────────────────────────────────────────────
# (k)  Test  +  Confusion Matrix
# ──────────────────────────────────────────────────────────────────────────────
def test(model: CNN, test_loader: DataLoader) -> tuple[float, np.ndarray]:
    """
    Runs the model on the test set.

    Returns
    -------
    test_accuracy  : float
    confusion_matrix : ndarray of shape (num_classes, num_classes)
        Entry [predicted_class, true_class] counts how often the model
        predicted `predicted_class` for a sample whose true label is
        `true_class`  (exactly as defined in the exercise specification).
    """
    model.eval()
    num_classes      = len(CATEGORIES)
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    correct          = 0
    total            = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            # No labels passed to forward → loss = None (inference mode)
            _, logits = model(images)
            preds     = logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total   += labels.size(0)

            for pred, true in zip(preds.cpu().numpy(), labels.cpu().numpy()):
                confusion_matrix[pred][true] += 1

    test_accuracy = correct / total if total > 0 else 0.0
    return test_accuracy, confusion_matrix


# ──────────────────────────────────────────────────────────────────────────────
# (i)  Training loop
# ──────────────────────────────────────────────────────────────────────────────
def train(
    model:       CNN,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    optimizer:    torch.optim.Optimizer,
    writer:       SummaryWriter,
) -> float:
    """
    Trains the model for up to NUM_EPOCHS epochs with early stopping.

    Workflow per batch:
      1. Zero gradients
      2. Forward pass → compute loss + predictions
      3. Backward pass → accumulate gradients
      4. SGD step → update weights

    Early stopping (j): saves the best model checkpoint whenever validation
    accuracy improves. Stops if no improvement for PATIENCE consecutive epochs.

    Returns
    -------
    best_val_accuracy : float
    """
    best_val_acc     = 0.0
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0
        correct    = 0
        total      = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # ── (i) Zero accumulated gradients ───────────────────────────
            optimizer.zero_grad()

            # ── (i) Forward pass ─────────────────────────────────────────
            loss, logits = model(images, labels)

            # ── (i) Backward pass (backpropagation) ──────────────────────
            loss.backward()

            # ── (i) Weight update (SGD step) ─────────────────────────────
            optimizer.step()

            epoch_loss += loss.item()
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)

        avg_train_loss = epoch_loss / len(train_loader)
        train_acc      = correct / total

        # ── (j) Validation step ──────────────────────────────────────────
        val_acc, val_loss = val(model, val_loader)

        # ── (a) TensorBoard logging ──────────────────────────────────────
        writer.add_scalar('Loss/train',      avg_train_loss, epoch)
        writer.add_scalar('Loss/val',        val_loss,       epoch)
        writer.add_scalar('Accuracy/train',  train_acc,      epoch)
        writer.add_scalar('Accuracy/val',    val_acc,        epoch)

        print(
            f"Epoch [{epoch + 1:>3}/{NUM_EPOCHS}]  "
            f"Train  loss={avg_train_loss:.4f}  acc={train_acc:.4f}  │  "
            f"Val    loss={val_loss:.4f}  acc={val_acc:.4f}"
        )

        # ── (j) Early stopping: save best model ──────────────────────────
        if val_acc > best_val_acc:
            best_val_acc     = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"          ✓ Best model saved  (val_acc={best_val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(
                    f"\nEarly stopping triggered after {epoch + 1} epochs "
                    f"(no improvement for {PATIENCE} epochs). "
                    f"Best val_acc = {best_val_acc:.4f}"
                )
                break

    return best_val_acc


# ──────────────────────────────────────────────────────────────────────────────
# Confusion-matrix printer
# ──────────────────────────────────────────────────────────────────────────────
def print_confusion_matrix(conf_matrix: np.ndarray) -> None:
    """Pretty-prints the confusion matrix and an interpretation."""
    print("\nConfusion Matrix")
    print("  Rows = predicted class  |  Columns = true class")
    print()

    col_w = 10
    header = f"{'':>{col_w}}" + "".join(f"{c:>{col_w}}" for c in CATEGORIES)
    print(header)
    print("-" * len(header))
    for i, cat in enumerate(CATEGORIES):
        row = f"{cat:>{col_w}}" + "".join(f"{conf_matrix[i][j]:>{col_w}}" for j in range(len(CATEGORIES)))
        print(row)

    print()
    print("Observation (Question k):")
    print("-" * 60)
    print(
        "The confusion matrix typically exposes a CLASS IMBALANCE problem.\n"
        "The 'car' category contains far more examples than 'rider', so the\n"
        "model tends to over-predict 'car' (taking the easy majority path).\n"
        "Riders are visually similar to persons and the model frequently\n"
        "confuses the two.  This is the expected outcome the exercise asks\n"
        "you to observe: real-world datasets are rarely balanced, and an\n"
        "imbalanced training set biases the model toward majority classes."
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main(data_root: str = DATA_ROOT) -> None:
    print(f"Device : {device}")
    print(f"Data   : {data_root}\n")

    # ── Load datasets ────────────────────────────────────────────────────
    print("Loading datasets …")
    train_ds = get_dataset(data_root, split='train')
    val_ds   = get_dataset(data_root, split='val')
    test_ds  = get_dataset(data_root, split='test')
    print(f"  train={len(train_ds):>5}  val={len(val_ds):>4}  test={len(test_ds):>4} images (after filtering)\n")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ── Model, optimizer, TensorBoard ───────────────────────────────────
    model     = CNN(num_categories=len(CATEGORIES)).to(device)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    writer    = SummaryWriter(log_dir=LOG_DIR)

    print(model, "\n")
    print(f"Optimizer : SGD  lr={LR}  momentum={MOMENTUM}")
    print(f"Epochs    : {NUM_EPOCHS}  (early-stop patience={PATIENCE})\n")

    # ── (i, j)  Training ────────────────────────────────────────────────
    print("=" * 70)
    print("Training")
    print("=" * 70)
    best_val_acc = train(model, train_loader, val_loader, optimizer, writer)
    print(f"\nTraining complete.  Best val_acc = {best_val_acc:.4f}\n")

    # ── (k) Load best checkpoint and test ───────────────────────────────
    print("=" * 70)
    print("Test")
    print("=" * 70)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    test_acc, conf_matrix = test(model, test_loader)
    print(f"Test accuracy : {test_acc:.4f}\n")

    # ── (k) Confusion matrix + observation ──────────────────────────────
    print_confusion_matrix(conf_matrix)

    # ── Optional: save confusion matrix as PNG ───────────────────────────
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(conf_matrix, interpolation='nearest', cmap='Blues')
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(CATEGORIES)))
        ax.set_yticks(range(len(CATEGORIES)))
        ax.set_xticklabels(CATEGORIES)
        ax.set_yticklabels(CATEGORIES)
        ax.set_xlabel('True label')
        ax.set_ylabel('Predicted label')
        ax.set_title('Confusion Matrix')
        for i in range(len(CATEGORIES)):
            for j in range(len(CATEGORIES)):
                ax.text(j, i, str(conf_matrix[i][j]),
                        ha='center', va='center', color='black')
        fig.tight_layout()
        fig.savefig('confusion_matrix.png', dpi=120)
        print("\nConfusion matrix saved to confusion_matrix.png")
    except ImportError:
        pass  # matplotlib is optional

    writer.close()
    print("\nDone.  TensorBoard logs →", LOG_DIR)
    print("Run:  tensorboard --logdir", LOG_DIR)


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Exercise 5 – CNN training')
    parser.add_argument('--data', default=DATA_ROOT,
                        help='Path to cityscapesExtracted root folder')
    args = parser.parse_args()
    main(data_root=args.data)
