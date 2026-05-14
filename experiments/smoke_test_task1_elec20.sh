#!/bin/bash
#SBATCH -J task1_smoke_elec20
#SBATCH -p GPU-shared
#SBATCH --qos=gpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=21G
#SBATCH -t 0:45:00
#SBATCH --gres=gpu:l40s-48:1
#SBATCH -o /jet/home/%u/logs/%x_%j.out
#SBATCH -e /jet/home/%u/logs/%x_%j.err

set -uo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
SIF="/ocean/projects/ele240007p/$USER/csd_stgat_gpu.sif"
CODE="/ocean/projects/ele240007p/$USER/CSD_STGAT"
DATA="/ocean/projects/ele240007p/$USER/data/full_training_mixed_dataset_EEG_elec_20/full_training_mixed_dataset_EEG_elec_20"
SENSOR="/ocean/projects/ele240007p/$USER/sensor_locs_all"
CKPT="/ocean/projects/ele240007p/$USER/task1_results/checkpoints/smoke_elec_20"
LOGS="/ocean/projects/ele240007p/$USER/task1_results/logs"

mkdir -p /jet/home/$USER/logs
mkdir -p "$CKPT" "$LOGS"

# ── Job info ──────────────────────────────────────────────────────────────────
echo "=== Job info ==="
hostname; date
echo "USER=$USER  JOBID=$SLURM_JOB_ID"

# ── Pre-flight checks ────────────────────────────────────────────────────────
echo "=== Pre-flight checks ==="

ls -lh "$SIF" || { echo "ERROR: SIF not found at $SIF"; exit 1; }
ls "$DATA"/dist_mtx.mat || { echo "ERROR: dist_mtx.mat missing in $DATA"; exit 1; }
NMAT=$(ls "$DATA"/*.mat 2>/dev/null | wc -l)
echo "  Training .mat files found: $NMAT"
[ "$NMAT" -gt 100 ] || { echo "ERROR: Too few .mat files ($NMAT)"; exit 1; }

ls "$SENSOR"/sensor_locs_alphax_alphay_1_20.mat || { echo "ERROR: sensor_locs p1 missing"; exit 1; }
ls "$SENSOR"/sensor_locs_alphax_alphay_2_20.mat || { echo "ERROR: sensor_locs p2 missing"; exit 1; }
ls "$SENSOR"/sensor_locs_alphax_alphay_4_20.mat || { echo "ERROR: sensor_locs p4 missing"; exit 1; }

ls "$CODE/swaroop_main_wrapped.py" || { echo "ERROR: swaroop_main_wrapped.py missing"; exit 1; }
ls "$CODE/_dgl_compat_shim.py" || { echo "ERROR: _dgl_compat_shim.py missing"; exit 1; }

echo "=== All pre-flight checks passed ==="

# ── Run inside container ──────────────────────────────────────────────────────
srun apptainer exec --nv --writable-tmpfs \
  --bind "$CODE":/workspace \
  --bind "$DATA":/workspace/Data/ready_data/full_training_mixed_dataset_EEG_elec_20 \
  --bind "$SENSOR":/workspace/Data/matlab_data_generation \
  --bind "$CKPT":/workspace/checkpoints \
  --bind "$LOGS":/workspace/logs \
  "$SIF" \
  sh -lc '
    set -e
    cd /workspace

    export PYTHONPATH=/workspace
    export DGLBACKEND=pytorch
    export DGL_GRAPHBOLT=0
    export LD_PRELOAD=""

    # Disable graphbolt (works around missing libgraphbolt library)
    echo "# graphbolt disabled" > /usr/local/lib/python3.10/dist-packages/dgl/graphbolt/__init__.py

    echo "=== GPU check ==="
    nvidia-smi | head -20

    echo "=== Import check ==="
    python3 -c "
import torch, dgl
import pytorch_lightning as pl
print(\"=== All imports OK ===\")
print(\"torch:\", torch.__version__)
print(\"CUDA :\", torch.cuda.is_available())
print(\"dgl  :\", dgl.__version__)
"

    echo "=== Starting smoke test training (task 1, elec_20, 2 epochs) ==="
    date

    python3 swaroop_main_wrapped.py \
      --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
      --test_dataset     full_training_mixed_dataset_EEG_elec_20 \
      --val_dataset      full_training_mixed_dataset_EEG_elec_20 \
      --EEG_elec         20 \
      --num_electrodes   20 \
      --task             1 \
      --epochs           2 \
      --batch_size       32 \
      --step_feat        70 \
      --step_ahead       15 \
      --heads            8 \
      --nhid             64 \
      --stgat_blocks     4 \
      --timeblock_layer  4 \
      --learning_rate    0.0001 \
      --weight_decay     0.0001 \
      --gpus             1 \
      --decay_patience   10 \
      --checkpoint_path_save /workspace/checkpoints \
      --log_path         /workspace/logs

    echo "=== Smoke test complete ==="
    date
  '
