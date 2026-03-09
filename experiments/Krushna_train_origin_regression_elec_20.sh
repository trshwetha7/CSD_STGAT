#!/bin/bash
#SBATCH -J origin_regression
#SBATCH -p GPU-shared
#SBATCH --qos=gpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=21G
#SBATCH -t 10:00:00
#SBATCH --gres=gpu:v100-16:1
#SBATCH -o /jet/home/%u/logs/%x_%j.out
#SBATCH -e /jet/home/%u/logs/%x_%j.err

set -uo pipefail

mkdir -p /jet/home/$USER/logs
mkdir -p /jet/home/$USER/CSD_STGAT/checkpoints/origin_regression/elec_20

echo "=== Job info ==="
hostname; date
echo "USER=$USER  JOBID=$SLURM_JOB_ID"

cd /jet/home/$USER/CSD_STGAT

echo "=== Sanity checks ==="
ls -lh /jet/home/$USER/containers/csd_stgat_gpu.sif
ls /ocean/projects/ele240007p/$USER/Data/full_training_mixed_dataset_EEG_elec_20/107.mat
ls /ocean/projects/ele240007p/$USER/Data/full_training_mixed_dataset_EEG_elec_20/dist_mtx.mat
echo "=== Checks passed ==="

srun apptainer exec --nv --writable-tmpfs \
  --bind /jet/home/$USER/CSD_STGAT:/workspace \
  --bind /jet/home/$USER/pip-packages:/pip-packages \
  --bind /ocean/projects/ele240007p/$USER/Data/full_training_mixed_dataset_EEG_elec_20:/workspace/Data/ready_data/full_training_mixed_dataset_EEG_elec_20 \
  /jet/home/$USER/containers/csd_stgat_gpu.sif \
  bash -lc '
    set -e
    cd /workspace

    echo "# graphbolt disabled" > /usr/local/lib/python3.10/dist-packages/dgl/graphbolt/__init__.py
    export PYTHONPATH=/pip-packages:/workspace

    echo "=== GPU check ==="
    nvidia-smi

    echo "=== Import check ==="
    python3 -c "
from modules.nets.swaroop_sep_nets import end2end_single_task_v2
from modules.nets.origin_regressor import OriginRegressor
import torch
print(\"Imports OK\")
print(\"CUDA:\", torch.cuda.is_available())
"

    echo "=== Starting origin regression training elec_20 ==="
    python3 swaroop_main.py \
      --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
      --test_dataset full_training_mixed_dataset_EEG_elec_20 \
      --val_dataset full_training_mixed_dataset_EEG_elec_20 \
      --EEG_elec 20 \
      --num_electrodes 20 \
      --task 5 \
      --transform normal \
      --epochs 150 \
      --batch_size 32 \
      --step_feat 290 \
      --heads 12 \
      --nhid 128 \
      --stgat_blocks 5 \
      --timeblock_layer 4 \
      --dropout 0.0 \
      --learning_rate 0.0001 \
      --weight_decay 0.0001 \
      --mlp_layers 3 \
      --readout_type GlobalAttention \
      --gpus 1 \
      --checkpoint_path_save checkpoints/origin_regression/elec_20 \
      --log_path checkpoints/origin_regression/elec_20 \
      --decay_patience 40

    echo "=== Training complete ==="
  '
