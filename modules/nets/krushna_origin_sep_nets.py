# origin_sep_nets.py
# The full model class. Wires together STGAT backbone → GlobalAttention pooling → OriginRegressor head. Also handles training/validation/test steps, Huber loss, and NE metric. This is the PyTorch Lightning module.
"""
Standalone model for Task 5: CSD Origin Regression (alphax, alphay).
Clean separation from swaroop_sep_nets.py — no task switching, no dead code.

Architecture:
    EEG input → STGAT → GlobalAttentionPooling → OriginRegressor → (alphax, alphay)

Loss:    Huber loss (delta=1.0) on (alphax, alphay) jointly
Metric:  Normalized Euclidean Error = ||pred - true||_2 / ||true||_2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam
from argparse import Namespace
import numpy as np

import dgl
import dgl.nn as dn

from .swrp_stgat import STGAT
from .linear import MLP
from .origin_regressor import OriginRegressor
from ..utils import stack_batch_graph


class OriginRegressionModel(pl.LightningModule):
    """
    End-to-end model for CSD origin regression.
    Predicts (alphax, alphay) in degrees from scalp EEG windows.
    """

    def __init__(self, g, args, train_loader=None, val_loader=None, test_loader=None):
        super(OriginRegressionModel, self).__init__()

        if isinstance(args, dict):
            args = Namespace(**{k: v for k, v in args.items() if not torch.is_tensor(v)})

        self.save_hyperparameters(args)
        self.args   = args
        self.g      = g
        self.lr     = args.learning_rate
        self.weight_decay = args.weight_decay

        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.test_loader  = test_loader

        self.val_losses       = []
        self.test_labels_pred = []
        self.test_labels_true = []

        # ── STGAT backbone (identical to swaroop_sep_nets) ────────────────────
        self.stgat = STGAT(
            g=g,
            num_nodes=args.num_electrodes * args.batch_size,
            num_timesteps_input=args.step_feat,
            nheads=args.heads,
            nhid=args.nhid,
            layers=args.stgat_blocks,
            timeblock_layer=args.timeblock_layer,
        )

        # ── Pooling (GlobalAttention, same as Task 3) ─────────────────────────
        self.pool = dn.pytorch.glob.GlobalAttentionPooling(
            gate_nn=MLP(
                in_feature=args.nhid,
                hidden_size=args.nhid,
                num_layers=2,
                output_size=1,
                dropout=args.dropout,
            ),
            feat_nn=MLP(
                in_feature=args.nhid,
                hidden_size=args.nhid,
                num_layers=2,
                output_size=args.nhid,
                dropout=args.dropout,
            ),
        )

        # ── Origin regression head ────────────────────────────────────────────
        # Bounds from dataset: alphax ~ [-50, 50], alphay ~ [-50, 50] degrees
        # Update these after running EDA if range differs
        self.origin_regressor = OriginRegressor(
            in_features=args.nhid,   # mult=1 for GlobalAttention
            x_range=(-50.0, 50.0),
            y_range=(-50.0, 50.0),
        )

        print(f"OriginRegressionModel initialized — elec={args.num_electrodes}")

    # ── Data loaders ──────────────────────────────────────────────────────────
    def train_dataloader(self): return self.train_loader
    def val_dataloader(self):   return self.val_loader
    def test_dataloader(self):  return self.test_loader

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(self, x):
        """
        Args:
            x: (B, n_elec, T) EEG input
        Returns:
            res: (B, 2) predicted (alphax, alphay) in degrees
        """
        x = x.flatten(0, 1)                    # (B*n_elec, T)
        g = stack_batch_graph(x, self.g)
        g = g.to(self.device)

        h   = self.stgat(x)                    # (B*n_elec, nhid)
        h   = self.pool(g, h)                  # (B, nhid)
        res = self.origin_regressor(h)         # (B, 2)
        return res

    # ── Shared step ───────────────────────────────────────────────────────────
    def _step(self, batch, test=False):
        x, y = batch
        x = x.to(self.device)

        # y: tensor([alphax, alphay]) shape (B, 2)
        origin_true = y.float().to(self.device)

        y_hat = self(x).float()                # (B, 2)

        # Huber loss on both coordinates jointly
        loss = F.huber_loss(y_hat, origin_true, delta=1.0)

        # Normalized Euclidean Error metric
        with torch.no_grad():
            euclidean_err = torch.sqrt(((y_hat - origin_true) ** 2).sum(dim=1))          # (B,)
            target_mag    = torch.sqrt((origin_true ** 2).sum(dim=1)).clamp(min=1e-6)    # (B,)
            metric = (euclidean_err / target_mag).mean()

        if test:
            self.test_labels_pred.append(y_hat.detach().cpu())
            self.test_labels_true.append(origin_true.detach().cpu())

        return loss, metric

    # ── Training / Validation / Test steps ───────────────────────────────────
    def training_step(self, batch, batch_idx):
        loss, metric = self._step(batch)
        self.log_dict({'loss': loss, 'train_metric': metric},
                      on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        print(f'train_metric (NE): {metric:.4f}')
        return loss

    def validation_step(self, batch, batch_idx):
        loss, metric = self._step(batch)
        self.log_dict({'val_loss': loss, 'val_metric': metric},
                      on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        print(f'val_metric (NE): {metric:.4f}')

        if batch_idx == 0:
            self.val_losses.append([])
        self.val_losses[-1].append(loss.cpu())
        return loss

    def test_step(self, batch, batch_idx):
        loss, metric = self._step(batch, test=True)
        self.log_dict({'test_loss': loss, 'test_metric': metric},
                      on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)
        print(f'test_metric (NE): {metric:.4f}')
        return {'test_loss': loss, 'test_metric': metric}

    # ── Optimizer ─────────────────────────────────────────────────────────────
    def configure_optimizers(self):
        optim = Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, factor=0.5, patience=self.args.decay_patience, threshold=1e-5
        )
        return {'optimizer': optim, 'lr_scheduler': scheduler, 'monitor': 'val_loss'}