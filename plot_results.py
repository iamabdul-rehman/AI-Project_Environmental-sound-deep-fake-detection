import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np  # <--- NEW IMPORT
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  # <--- NEW IMPORT

# --- CONFIGURATION ---
HISTORY_PATH = 'results/training_history.csv'
VALIDATION_DATA_PATH = 'plots/validation_results.npz'  # <--- NEW PATH
OUTPUT_DIR = 'plots'
CLASS_NAMES = ['Real', 'Fake']  # Adjust based on your model's class indices (0: Real, 1: Fake)


def plot_learning_curves(df):
    """Plots Accuracy vs. Epochs and Loss vs. Epochs."""
    # Ensure the output directory exists
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    epochs = df.index + 1  # Epochs starting from 1

    # 1. ACCURACY VS. EPOCHS (Learning Curve)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['train_acc'] * 100, label='Training Accuracy', color='blue')
    plt.plot(epochs, df['val_acc'] * 100, label='Validation Accuracy', color='orange')
    plt.title('Accuracy vs. Epochs (Learning Curve)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    acc_path = os.path.join(OUTPUT_DIR, 'accuracy_curve.pdf')
    plt.savefig(acc_path)
    plt.close()
    print(f"✅ Saved Accuracy plot to: {acc_path}")

    # 2. LOSS VS. EPOCHS (Optimization Curve)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['train_loss'], label='Training Loss', color='blue')
    plt.plot(epochs, df['val_loss'], label='Validation Loss', color='orange')
    plt.title('Loss vs. Epochs (Optimization Curve)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    loss_path = os.path.join(OUTPUT_DIR, 'loss_curve.pdf')
    plt.savefig(loss_path)
    plt.close()
    print(f"✅ Saved Loss plot to: {loss_path}")


# --- NEW FUNCTION FOR CONFUSION MATRIX ---
def plot_confusion_matrix():
    """Generates and plots the Confusion Matrix from validation results."""
    if not os.path.exists(VALIDATION_DATA_PATH):
        print(f"Error: Validation results file not found at {VALIDATION_DATA_PATH}.")
        print("Please run test_validation.py first to generate the data.")
        return

    # Load true and predicted labels from the .npz file
    data = np.load(VALIDATION_DATA_PATH)
    true_labels = data['true_labels']
    predicted_labels = data['predicted_labels']

    # Generate the Confusion Matrix
    cm = confusion_matrix(true_labels, predicted_labels)

    # Plot the Confusion Matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)

    # Customizing the plot for better visualization
    plt.figure(figsize=(8, 8))
    disp.plot(cmap=plt.cm.Blues, values_format='d')  # Use 'd' for integer counts
    plt.title('Confusion Matrix (Validation Set)')

    cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.pdf')
    plt.savefig(cm_path)
    plt.close()
    print(f"✅ Saved Confusion Matrix plot to: {cm_path}")


if __name__ == "__main__":

    # 1. Plot Learning Curves
    if os.path.exists(HISTORY_PATH):
        try:
            history_df = pd.read_csv(HISTORY_PATH)
            plot_learning_curves(history_df)
        except Exception as e:
            print(f"An error occurred while reading the history file: {e}")
    else:
        print(f"Error: Training history file not found at {HISTORY_PATH}.")

    print("\n---")

    # 2. Plot Confusion Matrix
    plot_confusion_matrix()

    print("---")