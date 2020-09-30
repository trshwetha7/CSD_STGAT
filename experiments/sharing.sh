#!/bin/bash

# Sharing exp
for original_density in 20 32 64
do
    for trial_density in 20 32 64
    do
        if [ $original_density -eq $trial_density ]; then
            continue
        fi
        for net in pna MLP
        do
            for task in 2 3 4 5
            do
                echo source_elec: $original_density trial_elec: $trial_density task: $task net: $net
                python main_pred.py --extractor_type resnet \
                                    --resnet_type 34        \
                                    --dataset_dir_name full_training_mixed_dataset_EEG_elec_${trial_density}     \
                                    --log_path runs/res34_task${task}_batch_${batch}_${original_density}_to_${trial_density}_${net}   \
                                    --test_dataset generic_perf_mixed_dataset_EEG_elec_${trial_density}   \
                                    --val_dataset generic_val_mixed_dataset_EEG_elec_${trial_density} \
                                    --checkpoint_path checkpoints/res34_task${task}_batch_${batch}_EEG_elec_${original_density}_${net}  \
                                    --test_only \
                                    --EEG_elec $trial_density      \
                                    --task $task    \
                                    --batch_size $batch  \
                                    --epochs 30  \
                                    --transform  standard,normal \
                                    --support_size 80 \
                                    --half_size \
                                    --update_avg_d \
                                    --original_density $original_density \
                                    --net $net
            done
        done
    done
done