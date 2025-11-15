# --- NEW FILE: predict_new_data.py ---

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import os
import argparse

# Import Wav2Vec2Classifier model structure
from model import Wav2Vec2Classifier
# Import the new InferenceDataset and the existing collate_fn
from train_utils import InferenceDataset, collate_fn
# Import the file finding function
from split_data import find_test_files

# --- CONFIGURATION ---
# Path to the best model checkpoint
CHECKPOINT_PATH = 'results/best_model.pt'
# Default name for the output CSV file
OUTPUT_CSV = 'predictions_new_data.csv'
# Wav2Vec2 model parameters must match the trained model
MODEL_NAME = "facebook/wav2vec2-base"
DROPOUT_RATE = 0.1
NUM_CLASSES = 2  # 0 and 1


def run_inference(test_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Collect Unlabeled Files
    test_files = find_test_files(test_dir)
    if not test_files:
        print(f"❌ Error: No audio files found in {test_dir}. Check the path.")
        return

    print(f"Found {len(test_files)} files for inference.")

    # 2. Setup DataLoader
    test_dataset = InferenceDataset(test_files)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # 3. Define and Load Model
    model = Wav2Vec2Classifier(
        num_classes=NUM_CLASSES,
        dropout_rate=DROPOUT_RATE,
        model_name=MODEL_NAME
    )
    model.to(device)

    # Load the best checkpoint weights
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ Error: Model checkpoint not found at {CHECKPOINT_PATH}. Train the model first!")
        return

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded model weights from {CHECKPOINT_PATH}")

    all_predictions = []
    all_filepaths = []

    # 4. Run Inference Loop
    with torch.no_grad():
        for inputs, filepaths in tqdm(test_loader, desc="Running Inference"):
            inputs = inputs.to(device)

            # The collate_fn returns filepaths in place of labels
            # Filepaths remain on CPU

            # Get logits from the model
            outputs = model(inputs)

            # Get the predicted class index (0 or 1)
            # torch.max(outputs, 1) finds the index of the highest probability
            _, predicted_indices = torch.max(outputs.data, 1)

            # Collect results
            all_predictions.extend(predicted_indices.cpu().numpy())
            all_filepaths.extend(filepaths)

            # 5. Save Results to CSV
    results_df = pd.DataFrame({
        'filepath': all_filepaths,
        'prediction': all_predictions
    })

    # Map the numerical prediction (0 or 1) to "no" or "yes"
    results_df['prediction_text'] = results_df['prediction'].map({0: 'no', 1: 'yes'})

    results_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Inference complete. Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a new, unlabeled audio dataset.")
    parser.add_argument('--test_dir', type=str, required=True,
                        help="Path to the directory containing the new, unlabeled audio files.")
    args = parser.parse_args()
    run_inference(args.test_dir)