# toa_triangulation.py
"""
Time-of-Arrival (ToA) Triangulation Baseline for CSD Origin Estimation.

Physics-based approach — no ML training required.
For each episode:
  1. Extract per-electrode CSD arrival times from labels
  2. Use known wave speed and electrode positions
  3. Find origin (alphax, alphay) via least-squares minimization:
       minimize Σ_i w_i * (t_i_obs - t_i_pred)²
       where t_i_pred = t0 + dist(electrode_i, origin) / (speed * fs)
  4. Report NE% for comparison against Method 1 (Direct Regression: 49.24%)

Usage (inside container on PSC):
    python3 toa_triangulation.py \
        --data_dir /workspace/Data/ready_data/full_training_mixed_dataset_EEG_elec_20 \
        --sensor_locs /workspace/Data/matlab_data_generation/sensor_locs_alphax_alphay_1_20.mat \
        --n_elec 20 \
        --out_dir checkpoints/toa_baseline/elec_20
"""

import argparse
import os
import glob
import numpy as np
import scipy.io as sio
import h5py
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')


# ── Constants ─────────────────────────────────────────────────────────────────
BRAIN_RADIUS_MM = 78.0   # standard brain radius used in CSD-STGAT


# ── Geometry helpers ──────────────────────────────────────────────────────────
def deg_to_cart(alphax_deg, alphay_deg, R=BRAIN_RADIUS_MM):
    """Convert (alphax, alphay) rotation angles in degrees to 3D Cartesian on sphere."""
    ax = np.deg2rad(alphax_deg)
    ay = np.deg2rad(alphay_deg)
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(ax), -np.sin(ax)],
                   [0, np.sin(ax),  np.cos(ax)]])
    Ry = np.array([[ np.cos(ay), 0, np.sin(ay)],
                   [0,           1, 0          ],
                   [-np.sin(ay), 0, np.cos(ay)]])
    p0 = np.array([0, 0, R])
    return Ry @ Rx @ p0


def cart_dist(pos1, pos2):
    """Euclidean distance in mm between two 3D Cartesian points."""
    return np.linalg.norm(pos1 - pos2)


def load_sensor_locs(path, n_elec):
    """Load electrode positions as (n_elec, 3) Cartesian array in mm."""
    try:
        with h5py.File(path, 'r') as f:
            ax = f['Alpha_x'][()].flatten()
            ay = f['Alpha_y'][()].flatten()
    except Exception:
        mat = sio.loadmat(path)
        ax = mat['Alpha_x'].flatten()
        ay = mat['Alpha_y'].flatten()

    assert len(ax) == n_elec, f"Expected {n_elec} electrodes, got {len(ax)}"
    positions = np.array([deg_to_cart(ax[i], ay[i]) for i in range(n_elec)])
    angles    = np.stack([ax, ay], axis=1)   # (n_elec, 2) in degrees
    return positions, angles


# ── Arrival time extraction ────────────────────────────────────────────────────
def get_arrival_times(labels):
    """
    Extract first CSD label timestamp per electrode.
    Returns dict {elec_idx: timestep} for electrodes with detections.
    Filters out electrodes with no detection.
    """
    arrivals = {}
    for i in range(labels.shape[0]):
        first = np.where(labels[i] == 1)[0]
        if len(first) > 0:
            arrivals[i] = int(first[0])
    return arrivals


# ── ToA objective function ────────────────────────────────────────────────────
def toa_objective(origin_deg, arrivals, elec_positions, speed_mm_per_step):
    """
    Least-squares residual for ToA triangulation.

    Args:
        origin_deg:        (2,) candidate origin [alphax, alphay] in degrees
        arrivals:          dict {elec_idx: timestep}
        elec_positions:    (n_elec, 3) electrode positions in mm
        speed_mm_per_step: wave speed in mm per timestep

    Returns:
        scalar residual (sum of squared time prediction errors)
    """
    origin_cart = deg_to_cart(origin_deg[0], origin_deg[1])

    # Compute predicted distances from origin to each electrode
    elec_idxs = list(arrivals.keys())
    t_obs     = np.array([arrivals[i] for i in elec_idxs], dtype=float)
    dists     = np.array([cart_dist(origin_cart, elec_positions[i]) for i in elec_idxs])

    # Predicted travel time in steps: dist / speed_mm_per_step
    t_pred_rel = dists / speed_mm_per_step   # relative travel times

    # t0: estimated wave start time (fit as offset)
    # Use least-squares to find best t0: t_obs = t0 + t_pred_rel
    t0 = np.mean(t_obs - t_pred_rel)
    t_pred = t0 + t_pred_rel

    # Weighted residual — weight by inverse variance (uniform here)
    residuals = t_obs - t_pred
    return np.sum(residuals ** 2)


# ── Per-episode ToA triangulation ────────────────────────────────────────────
def triangulate_origin(arrivals, elec_positions, speed_mm_min, fs_steps_per_min,
                        n_restarts=8):
    """
    Find origin by minimizing ToA residual with multiple random restarts.

    Args:
        arrivals:          dict {elec_idx: timestep}
        elec_positions:    (n_elec, 3) in mm
        speed_mm_min:      wave speed in mm/min
        fs_steps_per_min:  sampling rate in steps/min
        n_restarts:        number of random restarts for optimizer

    Returns:
        (alphax_pred, alphay_pred) in degrees
    """
    speed_mm_per_step = speed_mm_min / fs_steps_per_min

    best_result = None
    best_loss   = np.inf

    # Initial guesses: grid over [-45, 45] x [-45, 45] degrees
    init_points = []
    for ax0 in np.linspace(-40, 40, 4):
        for ay0 in np.linspace(-40, 40, 4):
            init_points.append([ax0, ay0])

    # Add a few random restarts
    rng = np.random.default_rng(42)
    for _ in range(n_restarts):
        init_points.append(rng.uniform(-45, 45, size=2).tolist())

    for x0 in init_points:
        try:
            result = minimize(
                toa_objective,
                x0=x0,
                args=(arrivals, elec_positions, speed_mm_per_step),
                method='Nelder-Mead',
                options={'xatol': 0.1, 'fatol': 1.0, 'maxiter': 2000}
            )
            if result.fun < best_loss:
                best_loss   = result.fun
                best_result = result.x
        except Exception:
            continue

    if best_result is None:
        return 0.0, 0.0

    return float(best_result[0]), float(best_result[1])


# ── Evaluate on all test episodes ────────────────────────────────────────────
def evaluate(data_dir, sensor_locs_path, n_elec, fs_steps_per_min, out_dir,
             max_episodes=None):
    """
    Run ToA triangulation on all episodes and compute NE%.
    """
    os.makedirs(out_dir, exist_ok=True)

    elec_positions, elec_angles = load_sensor_locs(sensor_locs_path, n_elec)
    print(f"Loaded {n_elec} electrode positions.")

    mat_files = sorted(glob.glob(os.path.join(data_dir, '*.mat')))
    mat_files = [f for f in mat_files if 'dist_mtx' not in f]
    if max_episodes:
        mat_files = mat_files[:max_episodes]

    print(f"Processing {len(mat_files)} episodes...")

    preds, trues = [], []
    skipped = 0

    for idx, fpath in enumerate(mat_files):
        try:
            mat = sio.loadmat(fpath)
        except Exception:
            skipped += 1
            continue

        labels     = mat['labels']          # (n_elec, T)
        speed      = float(mat['speed_CSD'].flatten()[0])  # mm/min
        alphax_true = float(mat['alphax'].flatten()[0])
        alphay_true = float(mat['alphay'].flatten()[0])

        arrivals = get_arrival_times(labels)

        # Need at least 3 electrodes for triangulation
        if len(arrivals) < 3:
            skipped += 1
            continue

        alphax_pred, alphay_pred = triangulate_origin(
            arrivals, elec_positions, speed, fs_steps_per_min
        )

        preds.append([alphax_pred, alphay_pred])
        trues.append([alphax_true, alphay_true])

        if (idx + 1) % 100 == 0:
            print(f"  {idx+1}/{len(mat_files)} done...")

    preds = np.array(preds)   # (N, 2)
    trues = np.array(trues)   # (N, 2)

    # ── Metrics ───────────────────────────────────────────────────────────────
    ax_mae  = np.abs(preds[:,0] - trues[:,0]).mean()
    ay_mae  = np.abs(preds[:,1] - trues[:,1]).mean()
    eucl    = np.sqrt(((preds - trues)**2).sum(axis=1))
    mag     = np.sqrt((trues**2).sum(axis=1)).clip(min=1e-6)
    ne      = eucl / mag

    print("\n" + "="*60)
    print(f"  TOA TRIANGULATION RESULTS — elec_{n_elec}")
    print("="*60)
    print(f"  Episodes evaluated : {len(preds)}  (skipped: {skipped})")
    print(f"  alphax  MAE        : {ax_mae:.4f} deg")
    print(f"  alphay  MAE        : {ay_mae:.4f} deg")
    print(f"  Euclidean error    : {eucl.mean():.4f} ± {eucl.std():.4f} deg")
    print(f"  NE%                : {ne.mean()*100:.2f}% ± {ne.std()*100:.2f}%")
    print("="*60)
    print(f"\n  COMPARISON (elec_{n_elec}):")
    print(f"  Direct Regression NE%  : 49.24%   (Method 1)")
    print(f"  ToA Triangulation NE%  : {ne.mean()*100:.2f}%   (Physics baseline)")
    delta = ne.mean()*100 - 49.24
    print(f"  Delta                  : {delta:+.2f}% ({'ML wins' if delta > 0 else 'Physics wins'})")
    print("="*60)

    # Save results
    np.save(os.path.join(out_dir, 'toa_preds.npy'), preds)
    np.save(os.path.join(out_dir, 'toa_trues.npy'), trues)
    print(f"\n  Results saved to {out_dir}/")

    return ne.mean() * 100


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',    required=True)
    parser.add_argument('--sensor_locs', required=True)
    parser.add_argument('--n_elec',      type=int, default=20)
    parser.add_argument('--fs',          type=float, default=32.5,
                        help='Sampling rate in steps/min (estimated ~32.5)')
    parser.add_argument('--out_dir',     default='checkpoints/toa_baseline/elec_20')
    parser.add_argument('--max_episodes', type=int, default=None)
    args = parser.parse_args()

    evaluate(
        data_dir=args.data_dir,
        sensor_locs_path=args.sensor_locs,
        n_elec=args.n_elec,
        fs_steps_per_min=args.fs,
        out_dir=args.out_dir,
        max_episodes=args.max_episodes,
    )