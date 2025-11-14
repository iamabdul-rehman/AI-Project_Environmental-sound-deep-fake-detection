import torch
from torch.utils.data import Dataset
from preprocess import compute_spectrogram, spectrogram_to_input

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
    ys_tensor = torch.tensor(ys)
    return xs_tensor, ys_tensor
