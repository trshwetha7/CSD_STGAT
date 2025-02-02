#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 48:00:00 # Adjust time as needed
#SBATCH --gpus=2 # Request 2 GPUs
#SBATCH --mail-type=ALL
#SBATCH --mail-user=mzhou5

cd /ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/

# First python call the download_dataset.py before running
# Each command will take about 45~50 hours to run.

module load anaconda3
conda activate CSD

python swaroop_main.py --task 2  \
                    --dataset_dir_name train_20 \
                    --test_dataset test_20   \
                    --val_dataset val_20 \
                    --EEG_elec 20 \
                    --transform  normal \
                    --epochs 100 \
                    --step_feat 130 \
                    --batch_size 50 \
                    --step_ahead 30 \
                    --learning_rate 0.00015 \
                    --heads 6 \
                    --nhid 128 \
                    --stgat_blocks 2 \
                    --timeblock_layer 2 \
                    --num_electrodes 20 \
                    --checkpoint_path_save checkpoints/origin_est/quad/test \
                    --log_path checkpoints/origin_est/quad/test \
                    2>&1 | tee checkpoints/origin_est/quad/test.log
