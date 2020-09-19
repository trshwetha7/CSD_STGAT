#!/bin/bash

elec=20
batch=60

# Train est
for net in pna MLP
do
    for support_size in 80 100 200
    do
        for task in 2 3 4 5
        do
            echo array_ele: $elec task: $task support: $support_size net: $net
            python main_pred.py --extractor_type resnet \
                                --resnet_type 34        \
                                --dataset_dir_name full_training_dataset_EEG_elec_${elec}_Subject_124    \
                                --log_path runs/res34_task${task}_batch_${batch}_${elec}_${support_size}_${net}   \
                                --test_dataset generic_perf_test_dataset_EEG_elec_${elec}_Subject_124   \
                                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}_Subject_124  \
                                --EEG_elec $elec      \
                                --task $task    \
                                --batch_size $batch  \
                                --epochs 10  \
                                --no_save   \
                                --transform  standard,normal \
                                --support_size $support_size \
                                --net $net
        done
    done
done