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

python main_lightning.py --extractor_type resnet \
                    --resnet_type 34        \
                    --dataset_dir_name full_training_mixed_dataset_EEG_elec_64     \
                    --test_dataset generic_perf_mixed_dataset_EEG_elec_64   \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_64 \
                    --log_path runs/res34_task4_batch_20_64_pna_pretrain  \
                    --checkpoint_path checkpoints/res_task4_batch_20_EEG_elec_64_pna \
                    --EEG_elec 64 \
                    --task 4    \
                    --batch_size 20  \
                    --epochs 20  \
                    --transform  standard,normal \
                    --half_size \
                    --net pna \
                    --support_size 40

exit