import matplotlib

matplotlib.use("Agg")  # Render to files or Streamlit without a desktop event loop.
import matplotlib.pyplot as plt
import numpy as np

from wisig import FEATURE_NAMES, RESULTS_DIR


def plot_model_accuracy(model_names, accuracies):
    plt.figure(figsize=(8, 5))
    plt.bar(model_names, accuracies)
    plt.ylim(0, 1.05)
    plt.title("Model Accuracy Comparison")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")

    for i, acc in enumerate(accuracies):
        plt.text(i, acc + 0.02, f"{acc:.2f}", ha="center")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_accuracy_comparison.png", dpi=300)
    plt.close()


def plot_confusion_matrix(cm, labels, model_name):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(range(len(labels)), labels, rotation=45)
    plt.yticks(range(len(labels)), labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), color="white" if cm[i, j] < cm.max() / 2 else "black", ha="center", va="center")

    plt.colorbar()
    plt.tight_layout()

    filename = f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png"
    plt.savefig(RESULTS_DIR / filename, dpi=300)
    plt.close()


def plot_feature_importance(model):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    sorted_names = [FEATURE_NAMES[i] for i in indices]
    sorted_values = importances[indices]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(sorted_values)), sorted_values)
    plt.xticks(range(len(sorted_values)), sorted_names, rotation=75, ha="right")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Feature")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "random_forest_feature_importance.png", dpi=300)
    plt.close()
