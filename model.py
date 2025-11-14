import torch
import torch.nn as nn

class LSTM_Spectrogram(nn.Module):
    def __init__(self, input_size=64, hidden_size=128, num_layers=2, num_classes=2,
                 bidirectional=True, dropout=0.3):
        super(LSTM_Spectrogram, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        # LSTM layer with dropout
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size * (2 if bidirectional else 1), 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x shape: (batch, channels=1, freq_bins, time_frames)
        # Squeeze channel if needed and transpose to (batch, time, features)
        x = x.squeeze(1).permute(0, 2, 1)  # (B, T, F)

        # LSTM
        out, _ = self.lstm(x)  # out: (B, T, hidden*directions)

        # Use last time step
        out = out[:, -1, :]  # (B, hidden*directions)

        # Fully connected
        out = self.fc1(out)
        out = torch.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out
