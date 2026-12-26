import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from model import CNNModel


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset paths
DATA_DIR = PROJECT_ROOT / "datasets"

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

# Training settings
EPOCHS = 20
BATCH_SIZE = 32
IMG_SIZE = 64
LEARNING_RATE = 0.001
RANDOM_SEED = 42

# Output directories
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"

for directory in [MODEL_DIR, FIGURE_DIR, REPORT_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Output files
MODEL_PATH = MODEL_DIR / "best_model.pth"
HISTORY_PATH = LOG_DIR / "training_history.csv"
LOG_PATH = LOG_DIR / "training_logs.txt"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# LOGGING
# ============================================================

class Logger:

    def __init__(self, log_path):

        self.terminal = sys.stdout
        self.log_file = open(log_path, "w", encoding="utf-8")

    def write(self, message):

        self.terminal.write(message)
        self.log_file.write(message)

    def flush(self):

        self.terminal.flush()
        self.log_file.flush()

    def close(self):

        self.log_file.close()


# ============================================================
# DATA TRANSFORMS
# ============================================================

def get_transforms(img_size):

    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),

        transforms.RandomRotation(20),

        transforms.RandomAffine(
            degrees=0,
            translate=(0.2, 0.2),
            shear=20
        ),

        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    evaluation_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),

        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    return train_transform, evaluation_transform


# ============================================================
# DATASET
# ============================================================

def load_datasets():

    train_transform, evaluation_transform = get_transforms(IMG_SIZE)

    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        VAL_DIR,
        transform=evaluation_transform
    )

    class_names = train_dataset.classes

    if val_dataset.classes != class_names:
        raise ValueError(
            "Training and validation class mappings differ."
        )

    if len(class_names) == 0:
        raise ValueError("No classes found in the training dataset.")

    return train_dataset, val_dataset, class_names


# ============================================================
# TRAINING AND VALIDATION
# ============================================================

def run_epoch(model, loader, criterion, optimizer, device, training):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc="Training" if training else "Validation",
        leave=False
    )

    with torch.set_grad_enabled(training):

        for images, labels in progress:

            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += batch_size

            progress.set_postfix(
                loss=f"{total_loss / total:.4f}"
            )

    if total == 0:
        raise ValueError("Dataset contains no images.")

    epoch_loss = total_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# TRAINING HISTORY
# ============================================================

def save_training_history(history):

    df = pd.DataFrame(history)

    df.to_csv(HISTORY_PATH, index=False)

    # Training and validation loss
    plt.figure(figsize=(10, 5))

    plt.plot(
        df["epoch"],
        df["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        df["epoch"],
        df["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "training_loss.png",
        dpi=300
    )

    plt.close()

    # Training and validation accuracy
    plt.figure(figsize=(10, 5))

    plt.plot(
        df["epoch"],
        df["train_accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        df["epoch"],
        df["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Validation Accuracy")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "training_accuracy.png",
        dpi=300
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    # Check dataset directories
    for directory in [TRAIN_DIR, VAL_DIR, TEST_DIR]:

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {directory}"
            )

    set_seed(RANDOM_SEED)

    logger = Logger(LOG_PATH)
    sys.stdout = logger

    try:

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("=" * 60)
        print("NEPALI HANDWRITTEN CHARACTER RECOGNITION")
        print("CNN TRAINING")
        print("=" * 60)

        print(f"Device: {device}")
        print(f"Dataset: {DATA_DIR}")
        print(f"Epochs: {EPOCHS}")
        print(f"Batch size: {BATCH_SIZE}")
        print(f"Image size: {IMG_SIZE}")
        print(f"Learning rate: {LEARNING_RATE}")
        print(f"Random seed: {RANDOM_SEED}")

        # Load training and validation datasets
        train_dataset, val_dataset, class_names = load_datasets()

        print("\nDataset Information")
        print("-" * 40)

        print(f"Number of classes: {len(class_names)}")
        print(f"Training images: {len(train_dataset)}")
        print(f"Validation images: {len(val_dataset)}")

        print("\nTest dataset is reserved for evaluation.")

        # Data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda"
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda"
        )

        # Initialize model
        model = CNNModel(len(class_names)).to(device)

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        best_val_acc = -1.0
        history = []

        print("\nStarting training...\n")

        # Training loop
        for epoch in range(EPOCHS):

            print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
            print("-" * 40)

            train_loss, train_acc = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                training=True
            )

            val_loss, val_acc = run_epoch(
                model,
                val_loader,
                criterion,
                optimizer,
                device,
                training=False
            )

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Train Accuracy: {train_acc:.2f}%")

            print(f"Validation Loss: {val_loss:.4f}")
            print(f"Validation Accuracy: {val_acc:.2f}%")

            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc
            })

            # Save the best model based on validation accuracy
            if val_acc > best_val_acc:

                best_val_acc = val_acc

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": IMG_SIZE,
                    "best_val_accuracy": best_val_acc,
                    "epoch": epoch + 1,
                    "seed": RANDOM_SEED,
                    "learning_rate": LEARNING_RATE,
                    "batch_size": BATCH_SIZE
                }, MODEL_PATH)

                print("\nBest model checkpoint saved!")

            # Save history after every epoch
            pd.DataFrame(history).to_csv(
                HISTORY_PATH,
                index=False
            )

        # Save final training history and plots
        save_training_history(history)

        print("\n" + "=" * 60)
        print("TRAINING COMPLETED")
        print("=" * 60)

        print(f"Best validation accuracy: {best_val_acc:.2f}%")
        print(f"Model saved: {MODEL_PATH}")
        print(f"History saved: {HISTORY_PATH}")

        print("\nRun evaluate.py separately to evaluate the test dataset.")

    finally:

        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
