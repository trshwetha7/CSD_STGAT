#!/bin/bash

#SBATCH -p GPU
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:p100:2
#SBATCH --mail-type=ALL

source ~/.bashrc
conda activate CSD

for elec in 20
do
    for lr in 0.0005 0.001
    do 
        for extractor in inception MS_resnet
        do
            for layers in 3 4
            do
                for hiddens in 64 128 256
                do
                    python main_lightning.py    --extractor_type ${extractor} \
                                                --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
                                                --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}   \
                                                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
                                                --task 2  \
                                                --gpus 1   \
                                                --nodes 1  \
                                                --learning_rate ${lr} \
                                                --batch_size 50 \
                                                --EEG_elec ${elec} \
                                                --epochs 10 \
                                                --log_path runs/task2_elec${elec}_${extractor}_hid${hiddens}_layers${layers}_lr${lr}  \
                                                --checkpoint_path runs/task2_elec${elec}_${extractor}_hid${hiddens}_layers${layers}_lr${lr}/checkpoints \
                                                --hiddens ${hiddens}
                done
            done
        done
    done
done