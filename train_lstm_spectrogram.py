import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import os
import pandas as pd # <--- ADDED IMPORT FOR PANDAS

# Assuming 'dataset.py', 'model.py', and 'utils.py' are in the same directory
from model import LSTM_Spectrogram
from utils import save_checkpoint
from train_utils import SpeechDataset, collate_fn


# --- NEW FUNCTION TO LOAD FILE PATHS AND INFER LABELS ---
def load_files_and_labels(filepaths_file):
    """
    Loads file paths from a text file and infers labels based on the path
    (assumes 'real' or 'fake' is in the path string).
    """
    if not os.path.exists(filepaths_file):
        raise FileNotFoundError(f"File not found: {filepaths_file}. Please run split_data.py first.")

    with open(filepaths_file, 'r') as f:
        files = [line.strip() for line in f if line.strip()]

    labels = []
    # Infer label from the path structure: 0 for real, 1 for fake
    # This relies on the file paths containing 'real' or 'fake', which
    # the split_data.py script ensured.
    for f in files:
        if '/real/' in f.lower().replace('\\', '/'):  # Check for both forward/backward slashes
            labels.append(0)
        elif '/fake/' in f.lower().replace('\\', '/'):
            labels.append(1)
        else:
            # This should ideally not happen if split_data.py worked correctly
            raise ValueError(f"Could not determine class for file: {f}. Check the file path format.")

    # Assuming two classes: 0 (real) and 1 (fake)
    classes = {0: 'real', 1: 'fake'}
    return files, labels, classes


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n\n\n")
    print(f"Using device: {device}")

    # --- UPDATED DATA LOADING ---
    train_files, train_labels, classes = load_files_and_labels("new_train_files.txt")
    val_files, val_labels, _ = load_files_and_labels("new_val_files.txt")

    if len(train_files) == 0 or len(val_files) == 0:
        raise RuntimeError("No training or validation files found in the .txt lists.")

    print(f"Found {len(train_files)} training and {len(val_files)} validation files.")
    print(f"Classes: {classes}")

    # Datasets and loaders
    train_dataset = SpeechDataset(train_files, train_labels, classes)
    val_dataset = SpeechDataset(val_files, val_labels, classes)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Model
    model = LSTM_Spectrogram(
        input_size=126,
        hidden_size=128,
        num_layers=2,
        num_classes=len(classes),
        bidirectional=True,
        dropout=0.5
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    # Weight decay increased to 5e-4 to combat 9% overfitting gap
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    best_acc = 0.0
    early_stop_counter = 0

    # 1. INITIALIZE HISTORY LISTS
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    for epoch in range(1, args.epochs + 1):
        print(f"\n===== Epoch {epoch}/{args.epochs} =====")

        # Training
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for inputs, labels in tqdm(train_loader, desc="Training", ncols=100, colour="blue"):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

        train_loss /= total
        train_acc = correct / total

        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validating", ncols=100, colour="green"):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)

        val_loss /= total
        val_acc = correct / total

        # 2. APPEND METRICS TO HISTORY
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch}: Train loss {train_loss:.4f} acc {train_acc * 100:.2f}% | "
              f"Val loss {val_loss:.4f} acc {val_acc * 100:.2f}%")

        # Step the scheduler
        scheduler.step(val_loss)

        # Save checkpoint
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        os.makedirs(args.out_dir, exist_ok=True)
        save_checkpoint({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc
        }, is_best, out_dir=args.out_dir, filename=f'checkpoint_epoch_{epoch}.pt')

        # Early stopping
        if early_stop_counter >= args.patience:
            print(f"⏹ Early stopping triggered after {epoch} epochs.")
            break

    # 3. SAVE HISTORY TO CSV FILE
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(args.out_dir, ' y.csv'), index=False)
    print(f"✅ Saved training history to {os.path.join(args.out_dir, 'training_history.csv')}")

    print(f"\n✅ Training finished. Best validation accuracy: {best_acc * 100:.2f}%")
    print(f"Models saved in '{args.out_dir}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Note: train_dir and val_dir are still required but their values are unused for data loading
    parser.add_argument('--train_dir', type=str, required=True,
                        help="Ignored for data loading; kept for argument parsing.")
    parser.add_argument('--val_dir', type=str, required=True,
                        help="Ignored for data loading; kept for argument parsing.")
    parser.add_argument('--out_dir', type=str, default='results')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=5, help="Early stopping patience")
    args = parser.parse_args()
    main(args)