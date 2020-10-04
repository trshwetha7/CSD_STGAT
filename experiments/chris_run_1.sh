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
                    --gpus 2    \
                    --task 4    \
                    --max_epochs 20  \
                    --transform  standard,normal \
                    --logger True \
                    --support_size 40 \
                    --auto_scale_batch_size power 

exit