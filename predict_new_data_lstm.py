# --- NEW FILE: predict_new_data_lstm.py ---

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns

# Import your original LSTM model structure
from model import LSTM_Spectrogram
# Import the new InferenceDataset and the existing collate_fn
from train_utils import InferenceDataset, collate_fn
# Import the file finding function
from split_data import find_test_files

# --- CONFIGURATION (MUST match your trained model) ---
CHECKPOINT_PATH = 'results/best_model.pt'
OUTPUT_CSV = 'predictions_lstm_new_data.csv'
# LSTM parameters (from your original train.py)
INPUT_SIZE = 126
HIDDEN_SIZE = 128
NUM_LAYERS = 2
NUM_CLASSES = 2
BIDIRECTIONAL = True
DROPOUT = 0.5
CLASS_NAMES = ['fake', 'real']  # Define the prediction names (0=no, 1=yes)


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
    model = LSTM_Spectrogram(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        bidirectional=BIDIRECTIONAL,
        dropout=DROPOUT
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

            # Get logits from the model
            outputs = model(inputs)

            # Get the predicted class index (0 or 1)
            _, predicted_indices = torch.max(outputs.data, 1)

            # Collect results
            all_predictions.extend(predicted_indices.cpu().numpy())
            all_filepaths.extend(filepaths)

            # 5. Save Results to CSV and Plot
    results_df = pd.DataFrame({
        'filepath': all_filepaths,
        'prediction': all_predictions
    })

    results_df['prediction_text'] = results_df['prediction'].map({0: CLASS_NAMES[0], 1: CLASS_NAMES[1]})

    results_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Inference complete. Results saved to {OUTPUT_CSV}")

    # 6. Plot Distribution
    plot_prediction_distribution(results_df)


def plot_prediction_distribution(df, output_path='plots/prediction_distribution_lstm.png'):
    """Generates a bar plot showing the count of 'yes' vs. 'no' predictions."""
    if not os.path.exists('plots'):
        os.makedirs('plots')

    plt.figure(figsize=(6, 5))
    sns.countplot(x='prediction_text', data=df, palette=['red', 'green'], order=CLASS_NAMES)
    plt.title('LSTM Model Prediction Distribution (Unlabeled Data)')
    plt.xlabel('Prediction')
    plt.ylabel('Count of Files')
    plt.savefig(output_path)
    plt.close()
    print(f"✅ Prediction distribution plot saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LSTM model inference on a new, unlabeled audio dataset.")
    parser.add_argument('--test_dir', type=str, required=True,
                        help="Path to the directory containing the new, unlabeled audio files.")
    args = parser.parse_args()
    run_inference(args.test_dir)