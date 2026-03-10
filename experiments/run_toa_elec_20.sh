#!/bin/bash
#SBATCH -J toa_elec_20
#SBATCH -p RM-shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o /jet/home/%u/logs/%x_%j.out
#SBATCH -e /jet/home/%u/logs/%x_%j.err

# Note: ToA is CPU-only (no GPU needed) — use RM-shared (cheaper, faster queue)

set -uo pipefail

mkdir -p /jet/home/$USER/logs
mkdir -p /jet/home/$USER/CSD_STGAT/checkpoints/toa_baseline/elec_20

echo "=== Job info ==="
hostname; date
echo "USER=$USER  JOBID=$SLURM_JOB_ID"

cd /jet/home/$USER/CSD_STGAT

echo "=== Sanity checks ==="
ls /ocean/projects/ele240007p/$USER/Data/full_training_mixed_dataset_EEG_elec_20/107.mat
ls /jet/home/$USER/CSD_STGAT/Data/matlab_data_generation/sensor_locs_alphax_alphay_1_20.mat
ls /jet/home/$USER/CSD_STGAT/toa_triangulation.py
echo "=== Checks passed ==="

srun apptainer exec --writable-tmpfs \
  --bind /jet/home/$USER/CSD_STGAT:/workspace \
  --bind /ocean/projects/ele240007p/$USER/Data/full_training_mixed_dataset_EEG_elec_20:/workspace/Data/ready_data/full_training_mixed_dataset_EEG_elec_20 \
  /jet/home/$USER/containers/csd_stgat_gpu.sif \
  bash -lc '
    set -e
    cd /workspace
    export PYTHONPATH=/workspace

    echo "=== Running ToA Triangulation — elec_20 ==="
    python3 toa_triangulation.py \
      --data_dir Data/ready_data/full_training_mixed_dataset_EEG_elec_20 \
      --sensor_locs Data/matlab_data_generation/sensor_locs_alphax_alphay_1_20.mat \
      --n_elec 20 \
      --fs 32.5 \
      --out_dir checkpoints/toa_baseline/elec_20

    echo "=== ToA complete ==="
  '