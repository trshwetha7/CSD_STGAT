#!/bin/bash
#SBATCH -p GPU
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:p100:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xujinl

for elec in 20
do
        for task in 4
        do
                CUDA_VISIBLE_DEVICES=1 python search_hparams.py --task ${task} \
                        --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
                        --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}  \
                        --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
                        --EEG_elec ${elec}   \
                        --batch_size 40 \
                        --epochs 10 \
                        --gpus 1 \
                        --trials 200 \
                        --weight_balancing
        done
done

# python main_lightning.py --task 0 \
#         --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
#         --test_dataset generic_perf_mixed_dataset_EEG_elec_20 \
#         --val_dataset generic_val_mixed_dataset_EEG_elec_20  \
#         --EEG_elec 20   \
#         --batch_size 40 \
#         --epochs 100 \
#         --condensed_dataset \
#         --hiddens 256 \
#         --layers 2 \
#         --extractor_type inception

# python main_lightning.py --task 0 \
#         --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
#         --test_dataset generic_perf_mixed_dataset_EEG_elec_20  \
#         --EEG_elec 20   \
#         --test_only  \
#         --checkpoint_path_load runs/elec20_task0_archive/elec20_task0_trial44_layer3_hid612_lr0.0000_netpna_extinception_wtdc0.0009_neigh9/checkpoint/epoch_val_loss\=0.268_v0.ckpt

