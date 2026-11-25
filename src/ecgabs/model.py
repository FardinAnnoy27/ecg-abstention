"""Compact 1D-CNN with RR-feature branch. About 16k parameters."""
import torch
import torch.nn as nn

from .config import N_CLASSES

N_RR = 6


class ECGAbstainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.rr = nn.Sequential(nn.Linear(N_RR, 16), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(64 + 16, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, N_CLASSES),
        )

    def forward(self, x, rr):
        h = self.conv(x.unsqueeze(1)).squeeze(-1)
        g = self.rr(rr)
        return self.head(torch.cat([h, g], dim=1))
