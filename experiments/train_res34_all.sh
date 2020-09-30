#!/bin/bash

elec=20
batch=50

# Train est
for net in pna MLP
do
    for lr in 0.00025 0.000125
    do
        for task in 0 1
        do
            echo array_ele: $elec task: $task lr: $lr net: $net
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
    done
done

# Train est
for net in pna MLP
do
    for support_size in 80 100 200
    do
        for task in 2 3 4 5
        do
            echo array_ele: $elec task: $task support_size: $support_size net: $net
            python main_pred.py --extractor_type resnet \
                                --resnet_type 34        \
                                --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec}     \
                                --log_path runs/res34_task${task}_batch_${batch}_${elec}_${support_size}_${net}   \
                                --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}   \
                                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec} \
                                --EEG_elec $elec      \
                                --task $task    \
                                --batch_size $batch  \
                                --epochs 30  \
                                --no_save   \
                                --transform  standard,normal \
                                --support_size $support_size \
                                --half_size \
                                --net $net
        done
    done
done


# Then do shallow vs. deep test. Choose the best deep and choose a corresponding shallow

# Then do density improvement test. Vary num of electrodes

# Then do density sharing test. Choose the best deep and vary electrodes and test.

# Then do patient generalization test. 

# Then do narrow test.
