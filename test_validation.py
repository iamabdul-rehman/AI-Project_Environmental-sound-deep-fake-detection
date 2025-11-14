import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
import argparse
#......
# Assuming these are available in your environment
from model import LSTM_Spectrogram
# Assuming 'train_lstm_spectrogram' is where load_files_and_labels lives (which was train.py in your prompt)
# You may need to rename this import if your file name is different.
from train_lstm_spectrogram import load_files_and_labels
from train_utils import SpeechDataset, collate_fn

# --- CONFIGURATION ---
# Assuming 'best_model.pt' is saved inside the 'results' directory by train.py
CHECKPOINT_PATH = 'results/best_model.pt'
VAL_FILE_LIST = 'new_val_files.txt'
OUTPUT_FILE = 'plots/validation_results.npz'

# Ensure the 'plots' directory exists for saving the results
os.makedirs('plots', exist_ok=True)


def test_validation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Validation Data
    # Note: Using load_files_and_labels from your train.py file.
    val_files, val_labels, classes = load_files_and_labels(VAL_FILE_LIST)
    val_dataset = SpeechDataset(val_files, val_labels, classes)
    # Batch size can be larger for inference
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)

    print(f"Loaded {len(val_files)} validation samples.")

    # 2. Define and Load Model
    # Architecture MUST match the trained model exactly!
    model = LSTM_Spectrogram(
        input_size=126,
        hidden_size=128,
        num_layers=2,
        num_classes=len(classes),
        bidirectional=True,
        dropout=0.5
    )
    model.to(device)

    # Load the best checkpoint weights
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ Error: Best model not found at {CHECKPOINT_PATH}. Train the model first!")
        return

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    # === CRITICAL FIX HERE ===
    # The checkpoint dictionary contains 'model_state_dict', which is what we need to load.
    if 'model_state_dict' not in checkpoint:
        print(f"❌ Error: Checkpoint file is missing 'model_state_dict' key. Check save_checkpoint function.")
        return

    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Loaded model weights from {CHECKPOINT_PATH}")

    # 3. CRUCIAL: Set model to evaluation mode
    model.eval()

    all_predictions = []
    all_true_labels = []

    # 4. Run Inference Loop
    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Evaluating Validation Set"):
            inputs = inputs.to(device)
            outputs = model(inputs)

            # Get the predicted class index (0 or 1)
            _, predicted_indices = torch.max(outputs.data, 1)

            # Collect results (move from GPU to CPU, then to NumPy)
            all_predictions.extend(predicted_indices.cpu().numpy())
            all_true_labels.extend(labels.cpu().numpy())

    # 5. Save Results for Plotting
    true_labels_array = np.array(all_true_labels)
    predicted_labels_array = np.array(all_predictions)

    np.savez(OUTPUT_FILE,
             true_labels=true_labels_array,
             predicted_labels=predicted_labels_array)

    print(f"\n✅ Evaluation complete. Saved true and predicted labels to {OUTPUT_FILE}")

    # Optional: Calculate and print the final validation accuracy again
    correct = (true_labels_array == predicted_labels_array).sum()
    total = len(true_labels_array)
    final_acc = correct / total
    print(f"Final Validation Accuracy: {final_acc * 100:.2f}%")


if __name__ == "__main__":
    test_validation()