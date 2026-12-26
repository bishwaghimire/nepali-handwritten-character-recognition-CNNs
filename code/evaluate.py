import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import CNNModel


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset paths
DATA_DIR = PROJECT_ROOT / "datasets"
TEST_DIR = DATA_DIR / "test"

# Evaluation settings
BATCH_SIZE = 32
RANDOM_SEED = 42

# Output directories
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"

for directory in [MODEL_DIR, FIGURE_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model checkpoint
MODEL_PATH = MODEL_DIR / "best_model.pth"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================

def load_test_dataset():

    if not TEST_DIR.is_dir():
        raise FileNotFoundError(
            f"Test dataset directory not found: {TEST_DIR}"
        )

    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=test_transform
    )

    if len(test_dataset) == 0:
        raise ValueError("Test dataset contains no images.")

    return test_dataset


# ============================================================
# MODEL LOADING
# ============================================================

def load_checkpoint(model_path, device):

    try:
        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            model_path,
            map_location=device
        )

    return checkpoint


def load_model(checkpoint, num_classes, device):

    model = CNNModel(num_classes).to(device)

    # Support both checkpoint formats
    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        metadata = checkpoint

    else:

        model.load_state_dict(checkpoint)

        metadata = {}

    model.eval()

    return model, metadata


# ============================================================
# PREDICTIONS
# ============================================================

def get_predictions(model, loader, device):

    y_true = []
    y_pred = []

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())

    return np.array(y_true), np.array(y_pred)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

def save_classification_report(y_true, y_pred, class_names):

    labels = list(range(len(class_names)))

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report")
    print("=" * 60)
    print(report)

    report_path = REPORT_DIR / "classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    df = pd.DataFrame(report_dict).transpose()

    df.to_csv(
        REPORT_DIR / "classification_report.csv"
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(y_true, y_pred, class_names):

    labels = list(range(len(class_names)))

    conf_matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    plt.figure(figsize=(18, 15))

    sns.heatmap(
        conf_matrix,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        cbar=True
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")

    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return conf_matrix


# ============================================================
# CHARACTER-WISE ACCURACY
# ============================================================

def analyze_character_accuracy(conf_matrix, class_names):

    correct = np.diag(conf_matrix)
    total = conf_matrix.sum(axis=1)

    accuracy = np.divide(
        correct,
        total,
        out=np.zeros(len(class_names), dtype=float),
        where=total != 0
    )

    print("\nCharacter-wise Accuracy")
    print("=" * 60)

    for character, acc in zip(class_names, accuracy):

        print(f"{character}: {acc * 100:.2f}%")

    df = pd.DataFrame({
        "Character": class_names,
        "Correct_Predictions": correct,
        "Total_Samples": total,
        "Accuracy": accuracy * 100
    })

    df.to_csv(
        REPORT_DIR / "character_accuracy.csv",
        index=False
    )

    # Plot
    plt.figure(figsize=(18, 7))

    plt.bar(class_names, accuracy * 100)

    plt.xticks(rotation=90)

    plt.xlabel("Character")
    plt.ylabel("Accuracy (%)")

    plt.title("Character-wise Accuracy")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "character_accuracy.png",
        dpi=300
    )

    plt.close()

    return accuracy


# ============================================================
# TOP CONFUSED CHARACTER PAIRS
# ============================================================

def analyze_confused_pairs(conf_matrix, class_names, top_n=10):

    conf_matrix_no_diag = conf_matrix.copy()

    np.fill_diagonal(conf_matrix_no_diag, 0)

    flat_indices = np.argsort(
        conf_matrix_no_diag,
        axis=None
    )[::-1]

    confused_pairs = []

    print("\nTop Confused Character Pairs")
    print("=" * 60)

    for idx in flat_indices:

        true_idx, predicted_idx = np.unravel_index(
            idx,
            conf_matrix.shape
        )

        count = conf_matrix_no_diag[true_idx, predicted_idx]

        if count == 0:
            break

        true_class = class_names[true_idx]
        predicted_class = class_names[predicted_idx]

        print(
            f"{true_class} -> {predicted_class}: {count} times"
        )

        confused_pairs.append({
            "True_Label": true_class,
            "Predicted_Label": predicted_class,
            "Count": int(count)
        })

        if len(confused_pairs) >= top_n:
            break

    df = pd.DataFrame(
        confused_pairs,
        columns=["True_Label", "Predicted_Label", "Count"]
    )

    df.to_csv(
        REPORT_DIR / "top_confused_pairs.csv",
        index=False
    )

    return confused_pairs


# ============================================================
# MISCLASSIFIED SAMPLES
# ============================================================

def analyze_misclassified(
    y_true,
    y_pred,
    test_dataset,
    class_names,
    sample_count=12,
    seed=42
):

    misclassified = np.where(y_true != y_pred)[0].tolist()

    print("\nMisclassification Analysis")
    print("=" * 60)

    print(f"Total misclassified samples: {len(misclassified)}")

    # Save CSV
    misclassified_data = []

    for idx in misclassified:

        image_path = test_dataset.samples[idx][0]

        misclassified_data.append({
            "Index": idx,
            "Image_Path": str(image_path),
            "True_Label": class_names[y_true[idx]],
            "Predicted_Label": class_names[y_pred[idx]]
        })

    df = pd.DataFrame(
        misclassified_data,
        columns=[
            "Index",
            "Image_Path",
            "True_Label",
            "Predicted_Label"
        ]
    )

    df.to_csv(
        REPORT_DIR / "misclassified_samples.csv",
        index=False
    )

    # Visualize random misclassified samples
    if misclassified:

        rng = random.Random(seed)

        samples = rng.sample(
            misclassified,
            min(sample_count, len(misclassified))
        )

        cols = 4
        rows = (len(samples) + cols - 1) // cols

        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(14, rows * 3)
        )

        axes = np.array(axes).reshape(-1)

        for ax, idx in zip(axes, samples):

            img, _ = test_dataset[idx]

            img = img.squeeze().numpy()

            # Reverse normalization for display
            img = img * 0.5 + 0.5

            ax.imshow(img, cmap="gray")

            ax.set_title(
                f"True: {class_names[y_true[idx]]}\n"
                f"Pred: {class_names[y_pred[idx]]}"
            )

            ax.axis("off")

        for ax in axes[len(samples):]:
            ax.axis("off")

        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "misclassified_samples.png",
            dpi=300
        )

        plt.close()

    return misclassified


# ============================================================
# ERROR FREQUENCY BY TRUE CLASS
# ============================================================

def analyze_error_frequency(misclassified, y_true, class_names):

    error_counts = Counter(
        class_names[y_true[idx]]
        for idx in misclassified
    )

    df = pd.DataFrame(
        error_counts.items(),
        columns=["True_Class", "Error_Count"]
    )

    df = df.sort_values(
        by="Error_Count",
        ascending=False
    )

    df.to_csv(
        REPORT_DIR / "error_frequency_by_class.csv",
        index=False
    )


# ============================================================
# WRONG PREDICTION DISTRIBUTION
# ============================================================

def analyze_wrong_predictions(misclassified, y_pred, class_names):

    wrong_pred_counts = Counter(
        class_names[y_pred[idx]]
        for idx in misclassified
    )

    df = pd.DataFrame(
        wrong_pred_counts.items(),
        columns=["Predicted_Class_WhenWrong", "Count"]
    )

    df = df.sort_values(
        by="Count",
        ascending=False
    )

    df.to_csv(
        REPORT_DIR / "wrong_prediction_distribution.csv",
        index=False
    )


# ============================================================
# CONFUSED PAIR VISUALIZATIONS
# ============================================================

def visualize_confused_pairs(
    confused_pairs,
    misclassified,
    y_true,
    y_pred,
    test_dataset,
    class_names,
    max_samples=6
):

    pair_samples = defaultdict(list)

    for idx in misclassified:

        true_class = class_names[y_true[idx]]
        predicted_class = class_names[y_pred[idx]]

        pair_samples[(true_class, predicted_class)].append(idx)

    for pair in confused_pairs:

        true_class = pair["True_Label"]
        predicted_class = pair["Predicted_Label"]
        count = pair["Count"]

        indices = pair_samples[(true_class, predicted_class)]

        if not indices:
            continue

        samples = indices[:max_samples]

        fig, axes = plt.subplots(
            len(samples),
            1,
            figsize=(7, len(samples) * 2.2),
            squeeze=False
        )

        fig.suptitle(
            f"{true_class} -> {predicted_class} ({count} errors)",
            fontsize=14
        )

        for row, idx in enumerate(samples):

            img, _ = test_dataset[idx]

            img = img.squeeze().numpy()
            img = img * 0.5 + 0.5

            ax = axes[row, 0]

            ax.imshow(img, cmap="gray")

            ax.set_title(
                f"True: {true_class} | Predicted: {predicted_class}"
            )

            ax.axis("off")

        plt.tight_layout()

        filename = (
            f"pair_{true_class}_to_{predicted_class}.png"
        )

        plt.savefig(
            FIGURE_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    set_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("NEPALI HANDWRITTEN CHARACTER RECOGNITION")
    print("MODEL EVALUATION")
    print("=" * 60)

    print(f"Device: {device}")
    print(f"Dataset: {DATA_DIR}")
    print(f"Model: {MODEL_PATH}")

    # Load checkpoint
    checkpoint = load_checkpoint(
        MODEL_PATH,
        device
    )

    # Get image size from checkpoint
    global IMG_SIZE

    IMG_SIZE = (
        checkpoint.get("img_size", 64)
        if isinstance(checkpoint, dict)
        else 64
    )

    # Load test dataset
    test_dataset = load_test_dataset()

    class_names = test_dataset.classes

    # Validate saved class mapping
    if (
        isinstance(checkpoint, dict)
        and "class_names" in checkpoint
        and checkpoint["class_names"] != class_names
    ):
        raise ValueError(
            "Dataset class mapping does not match the saved model."
        )

    print(f"\nNumber of classes: {len(class_names)}")
    print(f"Testing samples: {len(test_dataset)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Load model
    model, metadata = load_model(
        checkpoint,
        len(class_names),
        device
    )

    print("\nModel loaded successfully.")

    if "epoch" in metadata:
        print(f"Best checkpoint epoch: {metadata['epoch']}")

    if "best_val_accuracy" in metadata:
        print(
            f"Best validation accuracy: "
            f"{metadata['best_val_accuracy']:.2f}%"
        )

    # Generate predictions
    print("\nGenerating predictions...")

    y_true, y_pred = get_predictions(
        model,
        test_loader,
        device
    )

    overall_accuracy = 100.0 * np.mean(y_true == y_pred)

    print(f"\nOverall Test Accuracy: {overall_accuracy:.2f}%")

    # Classification report
    save_classification_report(
        y_true,
        y_pred,
        class_names
    )

    # Confusion matrix
    conf_matrix = save_confusion_matrix(
        y_true,
        y_pred,
        class_names
    )

    # Character-wise accuracy
    analyze_character_accuracy(
        conf_matrix,
        class_names
    )

    # Confused character pairs
    confused_pairs = analyze_confused_pairs(
        conf_matrix,
        class_names,
        top_n=10
    )

    # Misclassified samples
    misclassified = analyze_misclassified(
        y_true,
        y_pred,
        test_dataset,
        class_names,
        sample_count=12,
        seed=RANDOM_SEED
    )

    # Error distribution
    analyze_error_frequency(
        misclassified,
        y_true,
        class_names
    )

    analyze_wrong_predictions(
        misclassified,
        y_pred,
        class_names
    )

    # Individual confused-pair visualizations
    visualize_confused_pairs(
        confused_pairs,
        misclassified,
        y_true,
        y_pred,
        test_dataset,
        class_names
    )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Test Accuracy: {overall_accuracy:.2f}%")
    print(f"Misclassified Samples: {len(misclassified)}")

    print(f"\nFigures: {FIGURE_DIR}")
    print(f"Reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()
