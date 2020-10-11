#!/bin/bash

#SBATCH -p GPU
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:p100:2
#SBATCH --mail-type=ALL

source ~/.bashrc
conda activate CSD

task=3 # Change me
elec=20 # Change me

python search_hparams.py --task ${task} \
                --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
                --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}  \
                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
                --EEG_elec ${elec}   \
                --gpus 2 \
                --epochs 10 &
python search_hparams.py --task ${task} \
                --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
                --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}  \
                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
                --EEG_elec ${elec}   \
                --gpus 2 \
                --epochs 10
