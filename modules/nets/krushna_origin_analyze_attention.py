"""
GAT Attention Map Analysis for CSD Origin Regression (Task 5, elec_20)
- Loads trained checkpoint
- Extracts per-electrode attention weights from all STGATBlock layers
- Correlates attention distribution with true origin (alphax, alphay)
- Saves heatmap plots
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import sys, os

sys.path.insert(0, '/workspace')

from modules.nets.origin_sep_nets import OriginRegressionModel
from modules.nets.swrp_stgat import GATLayer
from modules.parse_args import parse_main
from modules.utils import get_loaders

# ── Config ────────────────────────────────────────────────────────────────────
CKPT = "checkpoints/origin_regression/elec_20/{epoch_val_loss:.3f}/epoch=149-step=43800.ckpt"
OUT_DIR = "checkpoints/origin_regression/elec_20/attention_analysis"
N_SAMPLES = 50   # number of test samples to analyze
N_ELEC    = 20

os.makedirs(OUT_DIR, exist_ok=True)

# ── Patch GATLayer to capture attention ──────────────────────────────────────
attention_store = {}   # layer_name -> list of attention tensors

original_forward = GATLayer.forward

def patched_forward(self, h, g, *args, **kwargs):
    h_flat = h.flatten(start_dim=1)
    if h_flat.shape[0] != g.number_of_nodes():
        from modules.utils import stack_batch_graph
        g = stack_batch_graph(h_flat, g)

    h_out, attn = self.gat_layer(g, h_flat, get_attention=True)
    # attn shape: (num_edges, num_heads, 1)
    # store mean over heads
    key = id(self)
    if key not in attention_store:
        attention_store[key] = []
    attention_store[key].append(attn.detach().cpu())

    if self.concat:
        h_out = h_out.flatten(1)
    else:
        h_out = h_out.mean(1)
    return h_out

GATLayer.forward = patched_forward

# ── Load model + data ─────────────────────────────────────────────────────────
print("Loading model...")
datasets, args, DGL_g = parse_main()
train_loader, test_loader, val_loader = get_loaders(args, datasets)

model = OriginRegressionModel.load_from_checkpoint(
    CKPT, g=DGL_g, args=args,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
)
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
DGL_g  = DGL_g.to(device)
model.g = DGL_g

print(f"Model loaded. Running inference on {N_SAMPLES} test samples...")

# ── Collect attention + predictions ──────────────────────────────────────────
all_attn_per_node = []   # (N_samples, N_elec) — mean attention received per electrode
all_preds  = []
all_trues  = []

with torch.no_grad():
    for i, (x, y) in enumerate(test_loader):
        if i >= N_SAMPLES:
            break

        attention_store.clear()

        x = x.to(device)
        y_hat = model(x)   # triggers patched forward → fills attention_store

        all_preds.append(y_hat.cpu())
        all_trues.append(y.float())

        # Aggregate attention across all GAT layers for this batch
        # Each entry in attention_store[key]: list of (num_edges, heads, 1) tensors
        batch_attn_layers = []
        for key, attn_list in attention_store.items():
            for attn in attn_list:
                # attn: (num_edges, heads, 1) — mean over heads
                attn_mean = attn.mean(dim=1).squeeze(-1)  # (num_edges,)
                batch_attn_layers.append(attn_mean)

        if batch_attn_layers:
            # Average across layers
            attn_avg = torch.stack(batch_attn_layers, dim=0).mean(dim=0)  # (num_edges,)

            # Map edge attention back to destination nodes
            # DGL graph: for each edge, dst node receives attention
            B = x.shape[0]
            g_batch = DGL_g  # single graph (will be stacked inside model)

            # Use simple per-node aggregation: sum incoming edge attentions
            # Edges are repeated B times in stacked graph
            n_edges_per_graph = DGL_g.number_of_edges()
            n_nodes_per_graph = N_ELEC

            # Reshape: (B * n_edges, ) → (B, n_edges)
            attn_per_sample = attn_avg[:B * n_edges_per_graph].reshape(B, n_edges_per_graph)

            # For each sample, aggregate to node level
            dst_nodes = DGL_g.edges()[1].cpu().numpy()  # destination nodes per edge
            node_attn = np.zeros((B, n_nodes_per_graph))
            for e_idx, dst in enumerate(dst_nodes):
                node_attn[:, dst] += attn_per_sample[:, e_idx].numpy()

            # Normalize per sample
            node_attn = node_attn / (node_attn.sum(axis=1, keepdims=True) + 1e-8)
            all_attn_per_node.append(node_attn)

preds = torch.cat(all_preds, dim=0).numpy()   # (N, 2)
trues = torch.cat(all_trues, dim=0).numpy()   # (N, 2)
attn_matrix = np.concatenate(all_attn_per_node, axis=0)  # (N, N_elec)

print(f"Collected attention for {len(preds)} samples, {N_ELEC} electrodes.")

# ── Load sensor locations ─────────────────────────────────────────────────────
import scipy.io as sio
sensor_path = "Data/matlab_data_generation/sensor_locs_alphax_alphay_1_20.mat"
try:
    sloc = sio.loadmat(sensor_path)
    # Try common key names
    for k in sloc:
        if not k.startswith('_'):
            print(f"sensor_locs key: {k}, shape: {sloc[k].shape}")
    sensor_locs = sloc[list(k for k in sloc if not k.startswith('_'))[0]]
    if sensor_locs.shape[0] == 3:
        sensor_locs = sensor_locs.T   # (N_elec, 3)
    print(f"Sensor locs shape: {sensor_locs.shape}")
    has_sensor_locs = True
except Exception as e:
    print(f"Could not load sensor locs: {e}")
    has_sensor_locs = False

# ── Plot 1: Mean attention heatmap across all test samples ────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

mean_attn = attn_matrix.mean(axis=0)   # (N_elec,)

axes[0].bar(range(N_ELEC), mean_attn, color='steelblue', edgecolor='navy', alpha=0.8)
axes[0].set_xlabel('Electrode Index', fontsize=12)
axes[0].set_ylabel('Mean Attention Weight', fontsize=12)
axes[0].set_title('Mean GAT Attention per Electrode\n(averaged over test samples)', fontsize=13)
axes[0].set_xticks(range(N_ELEC))
axes[0].grid(axis='y', alpha=0.3)

# Attention vs prediction error
errors = np.sqrt(((preds - trues)**2).sum(axis=1))   # Euclidean error per sample
top_attn_elec = attn_matrix.argmax(axis=1)            # electrode with highest attention per sample

axes[1].scatter(errors, attn_matrix.max(axis=1), alpha=0.5, color='tomato', edgecolors='darkred', s=40)
axes[1].set_xlabel('Euclidean Prediction Error (deg)', fontsize=12)
axes[1].set_ylabel('Max Attention Weight (any electrode)', fontsize=12)
axes[1].set_title('Prediction Error vs Peak Attention\n(does confident attention → better prediction?)', fontsize=13)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/attention_overview.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved attention_overview.png")

# ── Plot 2: Per-sample attention map (top 12 samples by error range) ──────────
sorted_idx = np.argsort(errors)
sample_indices = list(sorted_idx[:4]) + list(sorted_idx[len(sorted_idx)//2-2:len(sorted_idx)//2+2]) + list(sorted_idx[-4:])

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()

for plot_i, s_idx in enumerate(sample_indices):
    ax = axes[plot_i]
    ax.bar(range(N_ELEC), attn_matrix[s_idx], color='steelblue', alpha=0.7)
    ax.set_title(
        f"Sample {s_idx}\nTrue:({trues[s_idx,0]:.1f},{trues[s_idx,1]:.1f}) "
        f"Pred:({preds[s_idx,0]:.1f},{preds[s_idx,1]:.1f})\nErr:{errors[s_idx]:.1f}deg",
        fontsize=8
    )
    ax.set_xticks(range(0, N_ELEC, 4))
    ax.set_xlabel('Electrode', fontsize=7)
    ax.set_ylabel('Attn', fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(axis='y', alpha=0.3)

fig.suptitle('GAT Attention Maps — Best (top 4), Mid (middle 4), Worst (bottom 4) Predictions', fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/attention_per_sample.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved attention_per_sample.png")

# ── Plot 3: Attention vs origin quadrant ─────────────────────────────────────
# Split samples by origin quadrant: (+,+), (+,-), (-,+), (-,-)
quadrants = {
    'Q1 (+x,+y)': (trues[:,0]>0) & (trues[:,1]>0),
    'Q2 (-x,+y)': (trues[:,0]<0) & (trues[:,1]>0),
    'Q3 (-x,-y)': (trues[:,0]<0) & (trues[:,1]<0),
    'Q4 (+x,-y)': (trues[:,0]>0) & (trues[:,1]<0),
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for qi, (qname, mask) in enumerate(quadrants.items()):
    if mask.sum() == 0:
        axes[qi].set_title(f"{qname}\n(no samples)")
        continue
    mean_q_attn = attn_matrix[mask].mean(axis=0)
    axes[qi].bar(range(N_ELEC), mean_q_attn, color='mediumseagreen', edgecolor='darkgreen', alpha=0.8)
    axes[qi].set_title(f"{qname}  (n={mask.sum()})", fontsize=11)
    axes[qi].set_xlabel('Electrode Index', fontsize=10)
    axes[qi].set_ylabel('Mean Attention', fontsize=10)
    axes[qi].set_xticks(range(N_ELEC))
    axes[qi].grid(axis='y', alpha=0.3)

fig.suptitle('GAT Attention by Origin Quadrant\n(do different origin regions activate different electrodes?)', fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/attention_by_quadrant.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved attention_by_quadrant.png")

# ── Summary stats ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  ATTENTION ANALYSIS SUMMARY")
print("="*60)
print(f"  Samples analyzed   : {len(preds)}")
print(f"  Mean NE%%           : {(errors / (np.sqrt((trues**2).sum(axis=1)) + 1e-6)).mean()*100:.2f}%%")
print(f"  Most attended elec : {mean_attn.argmax()} (attn={mean_attn.max():.4f})")
print(f"  Least attended     : {mean_attn.argmin()} (attn={mean_attn.min():.4f})")
print(f"  Attention entropy  : {-(mean_attn * np.log(mean_attn + 1e-8)).sum():.4f} (max={np.log(N_ELEC):.4f})")
print(f"\n  Plots saved to: {OUT_DIR}/")
print("="*60)
