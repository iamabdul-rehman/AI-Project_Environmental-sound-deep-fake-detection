import torch
from torch.utils.data import Dataset
# Import the original feature functions for LSTM + Spectrogram
from preprocess import compute_spectrogram, spectrogram_to_input
import numpy as np


# --- 1. Labeled Dataset for Training/Validation (Original) ---
class SpeechDataset(Dataset):
    def __init__(self, filepaths, labels, classes):
        self.filepaths = filepaths
        self.labels = labels
        self.classes = classes
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        path = self.filepaths[idx]
        label = self.labels[idx]

        spec = compute_spectrogram(path)
        x = spectrogram_to_input(spec)  # shape: (time, features)

        y = self.class_to_idx[label]
        return x, y


# --- 2. Unlabeled Dataset for Inference on New Data (NEW) ---
class InferenceDataset(Dataset):
    """Dataset class for inference on new, unlabeled data."""

    def __init__(self, filepaths):
        self.filepaths = filepaths

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        path = self.filepaths[idx]

        # Compute Spectrogram features (same as SpeechDataset)
        spec = compute_spectrogram(path)
        x = spectrogram_to_input(spec)  # shape: (time, features)

        # When running inference, we return the features (x) and the file path (y)
        return x, path


def collate_fn(batch):
    xs, ys = zip(*batch)
    # Pad sequences to max length in batch for LSTM
    lengths = [x.shape[0] for x in xs]
    max_len = max(lengths)
    padded_xs = []

    for x in xs:
        if x.shape[0] < max_len:
            pad = torch.zeros((max_len - x.shape[0], x.shape[1]))
            x = torch.cat([x, pad], dim=0)
        padded_xs.append(x)

    xs_tensor = torch.stack(padded_xs)  # (batch, time, features)

    # --- CHANGE: Handle the ys output based on its type ---
    if isinstance(ys[0], int):
        # If ys are integer labels (from SpeechDataset)
        ys_output = torch.tensor(ys)
    else:
        # If ys are file paths (from InferenceDataset)
        ys_output = list(ys)

    return xs_tensor, ys_output