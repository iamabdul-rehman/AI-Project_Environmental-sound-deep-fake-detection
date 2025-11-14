import librosa
import numpy as np
import torch
import torchaudio

def compute_spectrogram(path, sr=16000, n_fft=512, hop_length=256, n_mels=64, max_duration=2.0):
    """
    Loads an audio file, trims/pads to fixed duration, and computes a normalized Mel spectrogram.
    Returns a tensor of shape (n_mels, time_frames)
    """
    y, sr = librosa.load(path, sr=sr)

    max_len = int(max_duration * sr)
    if len(y) < max_len:
        y = np.pad(y, (0, max_len - len(y)), mode='reflect')
    else:
        y = y[:max_len]

    spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    spectrogram = librosa.power_to_db(spectrogram, ref=np.max)

    # Normalize to zero mean, unit variance
    spectrogram = (spectrogram - np.mean(spectrogram)) / (np.std(spectrogram) + 1e-6)

    return spectrogram

def spectrogram_to_input(spec):
    """
    Converts spectrogram numpy array to PyTorch tensor for LSTM.
    Adds channel dimension if needed: (1, n_mels, time)
    """
    tensor = torch.tensor(spec, dtype=torch.float32)
    # LSTM expects (time, features), so transpose: (time_frames, n_mels)
    tensor = tensor.T
    return tensor
