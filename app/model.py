from __future__ import annotations

import os

import torch
from torch import nn


class DrowsinessNet(nn.Module):
    """
    Lightweight classifier over hand-crafted EAR features.
    Input features:
    [current_ear, rolling_mean_ear, rolling_min_ear, closed_frames_ratio]
    Output:
    drowsiness probability in [0,1]
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _initialize_reasonable_weights(model: DrowsinessNet) -> None:
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


def load_or_create_model(model_path: str, device: torch.device) -> DrowsinessNet:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model = DrowsinessNet().to(device)
    if os.path.exists(model_path):
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
    else:
        _initialize_reasonable_weights(model)
        torch.save(model.state_dict(), model_path)
    model.eval()
    return model
