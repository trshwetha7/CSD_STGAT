#!/bin/bash

#SBATCH -p GPU
#SBATCH -t 48:00:00
#SBATCH --gres=gpu:p100:2
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xujinl

# First python call the download_dataset.py before running
# Each command will take about 45~50 hours to run.

source ~/.bashrc
conda activate CSD

for elec in 20 32 64
do
    python main_lightning.py    --extractor_type MS_resnet \
                                --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
                                --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}   \
                                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
                                --task 3  \
                                --gpus 2    \
                                --nodes 1  \
                                --batch_size 40 \
                                --log_path runs/task_3_${elec}_elec_MS_700_lr_0.00025  \
                                --checkpoint_path checkpoints/task_3_${elec}_elec_MS_hidden_700_lr_0.00025 \
                                --hiddens 700
done
