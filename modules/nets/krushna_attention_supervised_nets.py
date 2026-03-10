# attention_supervised_nets.py
"""
Attention-Supervised Model for Task 5: CSD Origin Regression.

Key difference from origin_sep_nets.py:
    Loss = Huber(pred_origin, true_origin)
         + lambda_attn * KL(predicted_attention || target_attention)

Target attention is derived from electrode-to-origin distances:
    target_attn_i = softmax(-dist(electrode_i, true_origin) / temperature)

Electrode positions are loaded from sensor_locs_alphax_alphay_1_{N}.mat
as (Alpha_x, Alpha_y) in degrees — same space as origin labels.

This forces the GAT to attend to electrodes spatially close to the origin,
providing a stronger inductive bias for localization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam
from argparse import Namespace
import numpy as np
import scipy.io
import h5py
import os

import dgl
import dgl.nn as dn

from .swrp_stgat import GATLayer, STGATBlock, STGAT
from .linear import MLP
from .origin_regressor import OriginRegressor
from ..utils import stack_batch_graph


def load_sensor_locs(n_elec, base_path="Data/matlab_data_generation"):
    """
    Load electrode positions as (Alpha_x, Alpha_y) in degrees.
    Returns tensor of shape (n_elec, 2).
    """
    # Try subject_id=1 first (consistent with get_dataset.py)
    path = os.path.join(base_path, f"sensor_locs_alphax_alphay_1_{n_elec}.mat")
    try:
        with h5py.File(path, 'r') as f:
            ax = f['Alpha_x'][()].flatten()   # (n_elec,)
            ay = f['Alpha_y'][()].flatten()   # (n_elec,)
        locs = torch.tensor(np.stack([ax, ay], axis=1), dtype=torch.float)  # (n_elec, 2)
        print(f"Loaded sensor locs from {path}, shape={locs.shape}")
        return locs
    except Exception as e:
        print(f"Warning: could not load sensor locs: {e}")
        return None


def compute_target_attention(origin_true, sensor_locs, temperature=15.0):
    """
    Compute soft target attention distribution from electrode-origin distances.

    Args:
        origin_true:  (B, 2) true origin in degrees
        sensor_locs:  (n_elec, 2) electrode positions in degrees
        temperature:  softmax temperature — lower = more peaked

    Returns:
        target_attn: (B, n_elec) soft attention target (sums to 1 per sample)
    """
    # origin_true: (B, 2) → (B, 1, 2)
    # sensor_locs: (n_elec, 2) → (1, n_elec, 2)
    origin_exp = origin_true.unsqueeze(1)                        # (B, 1, 2)
    locs_exp   = sensor_locs.unsqueeze(0).to(origin_true.device) # (1, n_elec, 2)

    dist = torch.sqrt(((origin_exp - locs_exp) ** 2).sum(dim=2)) # (B, n_elec)
    target_attn = F.softmax(-dist / temperature, dim=1)           # (B, n_elec)
    return target_attn


class AttentionSupervisedModel(pl.LightningModule):
    """
    CSD origin regression with attention supervision.
    GAT attention is guided to focus on electrodes near the true origin.
    """

    def __init__(self, g, args, train_loader=None, val_loader=None, test_loader=None):
        super(AttentionSupervisedModel, self).__init__()

        if isinstance(args, dict):
            args = Namespace(**{k: v for k, v in args.items() if not torch.is_tensor(v)})

        self.save_hyperparameters(args)
        self.args   = args
        self.g      = g
        self.lr     = args.learning_rate
        self.weight_decay = args.weight_decay

        # Attention supervision weight — tune via args if needed
        self.lambda_attn = getattr(args, 'lambda_attn', 0.5)
        self.attn_temp   = getattr(args, 'attn_temp', 15.0)

        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.test_loader  = test_loader

        self.val_losses       = []
        self.test_labels_pred = []
        self.test_labels_true = []

        # ── Sensor locations ──────────────────────────────────────────────────
        self.sensor_locs = load_sensor_locs(args.num_electrodes)
        if self.sensor_locs is None:
            raise RuntimeError(f"Could not load sensor locs for {args.num_electrodes} electrodes.")

        # ── STGAT backbone ────────────────────────────────────────────────────
        self.stgat = STGAT(
            g=g,
            num_nodes=args.num_electrodes * args.batch_size,
            num_timesteps_input=args.step_feat,
            nheads=args.heads,
            nhid=args.nhid,
            layers=args.stgat_blocks,
            timeblock_layer=args.timeblock_layer,
        )

        # ── Pooling ───────────────────────────────────────────────────────────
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
        self.origin_regressor = OriginRegressor(
            in_features=args.nhid,
            x_range=(-50.0, 50.0),
            y_range=(-50.0, 50.0),
        )

        # ── Attention hooks storage ───────────────────────────────────────────
        self._attn_store = []
        self._register_attn_hooks()

        print(f"AttentionSupervisedModel initialized — elec={args.num_electrodes}, "
              f"lambda_attn={self.lambda_attn}, temp={self.attn_temp}")

    def _register_attn_hooks(self):
        """Patch all GATLayer.forward calls to capture attention weights."""
        self._hooked_layers = []
        for name, module in self.stgat.named_modules():
            if isinstance(module, GATLayer):
                self._hooked_layers.append((name, module))

        # Store original forward
        self._orig_gat_forward = GATLayer.forward

        attn_store = self._attn_store
        orig_forward = self._orig_gat_forward

        def patched_forward(self_layer, h, g, *args, **kwargs):
            h_flat = h.flatten(start_dim=1)
            if h_flat.shape[0] != g.number_of_nodes():
                g = stack_batch_graph(h_flat, g)
            # Move graph to same device as features
            g = g.to(h_flat.device)
            h_out, attn = self_layer.gat_layer(g, h_flat, get_attention=True)
            # attn: (num_edges, heads, 1) → mean over heads → (num_edges,)
            attn_store.append(attn.mean(dim=1).squeeze(-1))
            if self_layer.concat:
                h_out = h_out.flatten(1)
            else:
                h_out = h_out.mean(1)
            return h_out

        GATLayer.forward = patched_forward

    def _get_node_attention(self, batch_size):
        """
        Aggregate edge attentions to per-node (per-electrode) attention.
        Returns (B, n_elec) tensor or None if store is empty.
        """
        if not self._attn_store:
            return None

        n_elec     = self.args.num_electrodes
        n_edges_g  = self.g.number_of_edges()
        dst_nodes  = self.g.edges()[1].cpu()   # (n_edges_per_graph,)

        # Average attention across all GAT layers
        # Each entry: (B * n_edges_per_graph,)
        layer_attns = []
        for attn in self._attn_store:
            if attn.shape[0] == batch_size * n_edges_g:
                attn_reshaped = attn.reshape(batch_size, n_edges_g)  # (B, n_edges)
                layer_attns.append(attn_reshaped)

        if not layer_attns:
            return None

        attn_avg = torch.stack(layer_attns, dim=0).mean(dim=0)  # (B, n_edges)

        # Aggregate to node level: sum incoming edge attentions per electrode
        node_attn = torch.zeros(batch_size, n_elec, device=attn_avg.device)
        for e_idx, dst in enumerate(dst_nodes):
            node_attn[:, dst] += attn_avg[:, e_idx]

        # Normalize to probability distribution
        node_attn = node_attn / (node_attn.sum(dim=1, keepdim=True) + 1e-8)
        return node_attn  # (B, n_elec)

    # ── Data loaders ──────────────────────────────────────────────────────────
    def train_dataloader(self): return self.train_loader
    def val_dataloader(self):   return self.val_loader
    def test_dataloader(self):  return self.test_loader

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(self, x):
        self._attn_store.clear()
        x_flat = x.flatten(0, 1)
        g = stack_batch_graph(x_flat, self.g)
        g = g.to(self.device)
        h   = self.stgat(x_flat)
        h   = self.pool(g, h)
        res = self.origin_regressor(h)
        return res

    # ── Shared step ───────────────────────────────────────────────────────────
    def _step(self, batch, test=False):
        x, y = batch
        x = x.to(self.device)
        origin_true = y.float().to(self.device)   # (B, 2)

        self._attn_store.clear()
        y_hat = self(x).float()                   # (B, 2)

        # ── Primary loss: Huber on coordinates ────────────────────────────────
        huber_loss = F.huber_loss(y_hat, origin_true, delta=1.0)

        # ── Attention supervision loss ─────────────────────────────────────────
        attn_loss = torch.tensor(0.0, device=self.device)
        node_attn = self._get_node_attention(x.shape[0])

        if node_attn is not None:
            sensor_locs = self.sensor_locs.to(self.device)
            target_attn = compute_target_attention(
                origin_true.detach(), sensor_locs, self.attn_temp
            )  # (B, n_elec)

            # KL divergence: KL(target || predicted)
            # Both are distributions over n_elec electrodes
            attn_loss = F.kl_div(
                (node_attn + 1e-8).log(),   # predicted log-probs
                target_attn,                 # target probs
                reduction='batchmean'
            )

        total_loss = huber_loss + self.lambda_attn * attn_loss

        # ── Metric: Normalized Euclidean Error ────────────────────────────────
        with torch.no_grad():
            euclidean_err = torch.sqrt(((y_hat - origin_true) ** 2).sum(dim=1))
            target_mag    = torch.sqrt((origin_true ** 2).sum(dim=1)).clamp(min=1e-6)
            metric = (euclidean_err / target_mag).mean()

        if test:
            self.test_labels_pred.append(y_hat.detach().cpu())
            self.test_labels_true.append(origin_true.detach().cpu())

        return total_loss, huber_loss, attn_loss, metric

    # ── Training / Validation / Test ──────────────────────────────────────────
    def training_step(self, batch, batch_idx):
        loss, huber, attn, metric = self._step(batch)
        self.log_dict({
            'loss': loss, 'huber_loss': huber,
            'attn_loss': attn, 'train_metric': metric
        }, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        print(f'train_metric (NE): {metric:.4f}  huber: {huber:.4f}  attn: {attn:.4f}')
        return loss

    def validation_step(self, batch, batch_idx):
        loss, huber, attn, metric = self._step(batch)
        self.log_dict({
            'val_loss': loss, 'val_huber': huber,
            'val_attn_loss': attn, 'val_metric': metric
        }, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        print(f'val_metric (NE): {metric:.4f}')
        if batch_idx == 0:
            self.val_losses.append([])
        self.val_losses[-1].append(loss.cpu())
        return loss

    def test_step(self, batch, batch_idx):
        loss, huber, attn, metric = self._step(batch, test=True)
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