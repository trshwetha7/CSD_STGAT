#!/bin/bash

# Train a model for pna, MLP, each density, and each task.

for 
do
    # Task 0
    python main_pred.py --extractor_type resnet \
                        --resnet_type 18        \
                        --dataset_dir_name full_training_mixed_dataset_EEG_elec_20   \
                        --log_path runs/res18_task${task}_batch_${batch}_${elec}_${lr}_${net}   \
                        --train_only  \
                        --EEG_elec 20      \
                        --task $task    \
                        --batch_size $batch  \
                        --epochs 30  \
                        --transform  standard,normal \
                        --lr $lr \
                        --half_size \
                        --net pna

    # Task 0
    python main_pred.py --extractor_type resnet \
                        --resnet_type 18        \
                        --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec}    \
                        --log_path runs/res18_task${task}_batch_${batch}_${elec}_${lr}_${net}   \
                        --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}   \
                        --val_dataset generic_val_mixed_dataset_EEG_elec_${elec} \
                        --EEG_elec $elec      \
                        --task $task    \
                        --batch_size $batch  \
                        --epochs 30  \
                        --no_save   \
                        --transform  standard,normal \
                        --lr $lr \
                        --half_size \
                        --net $net
done