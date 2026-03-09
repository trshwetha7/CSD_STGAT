# The 2D output head. A 3-layer MLP that takes pooled STGAT features and outputs (alphax, alphay) in degrees. Sigmoid-bounded to the physical range.
"""
origin_regressor.py
===================
Predicts CSD wave origin as (alphax, alphay) rotation angles in degrees.
Direct regression — same proven pattern as SpeedRegressor.

Output bounds derived from dataset inspection:
  alphax: roughly [-50, 50] degrees
  alphay: roughly [-50, 50] degrees
  (will be confirmed/tightened after EDA)
"""

import torch
import torch.nn as nn


class OriginRegressor(nn.Module):
    """
    3-layer MLP predicting CSD origin as (alphax, alphay) in degrees.

    Args:
        in_features: size of input feature vector from STGAT backbone
        x_range:     (min, max) output bounds for alphax in degrees
        y_range:     (min, max) output bounds for alphay in degrees
    """

    def __init__(self, in_features, x_range=(-50.0, 50.0), y_range=(-50.0, 50.0)):
        super(OriginRegressor, self).__init__()

        self.x_min = x_range[0]
        self.x_max = x_range[1]
        self.y_min = y_range[0]
        self.y_max = y_range[1]

        self.mlp = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(256, 2),   # (alphax, alphay)
            nn.Sigmoid()         # bounded to [0, 1], scaled below
        )

    def forward(self, x):
        """
        Args:
            x: (B, in_features)
        Returns:
            out: (B, 2)  — [alphax_pred, alphay_pred] in degrees
        """
        raw = self.mlp(x)  # (B, 2), values in [0, 1]

        alphax = raw[:, 0] * (self.x_max - self.x_min) + self.x_min
        alphay = raw[:, 1] * (self.y_max - self.y_min) + self.y_min

        return torch.stack([alphax, alphay], dim=1)  # (B, 2)


def origin_normalized_error(pred, target):
    """
    Euclidean distance error in degrees, normalized by the target magnitude.
    NE = ||pred - target||_2 / ||target||_2

    Args:
        pred:   (B, 2) predicted (alphax, alphay)
        target: (B, 2) ground truth (alphax, alphay)
    Returns:
        mean NE across batch (scalar)
    """
    euclidean_error = torch.sqrt(((pred - target) ** 2).sum(dim=1))   # (B,)
    target_magnitude = torch.sqrt((target ** 2).sum(dim=1)).clamp(min=1e-6)  # (B,)
    ne = euclidean_error / target_magnitude
    return ne.mean()


def origin_euclidean_error_mm(pred, target):
    """
    Raw Euclidean distance error in degrees (interpretable metric).
    Args:
        pred:   (B, 2)
        target: (B, 2)
    Returns:
        mean distance error across batch (scalar)
    """
    return torch.sqrt(((pred - target) ** 2).sum(dim=1)).mean()