#!/bin/bash

elec=20
batch=70
# # Train pred, classification
# for net in pna MLP
# do
#     for lr in 0.00025 0.000125
#     do
#         for task in 0 1
#         do
#         echo task: $task lr: $lr net: $net
#         python main_pred.py --extractor_type resnet \
#                             --resnet_type 34        \
#                             --dataset_dir_name full_training_dataset_EEG_elec_${elec}_Subject_124    \
#                             --log_path runs/res34_task${task}_batch_${batch}_${elec}_${lr}_${net}   \
#                             --test_dataset generic_perf_test_dataset_EEG_elec_${elec}_Subject_124   \
#                             --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}_Subject_124  \
#                             --EEG_elec ${elec}         \
#                             --task $task    \
#                             --batch_size ${batch}  \
#                             --epochs 30  \
#                             --no_save   \
#                             --transform  standard,normal  \
#                             --lr $lr \
#                             --net $net
#         done
#     done
# done

# Train est
for net in pna MLP
do
    for loss in nll,mse mse nll
    do
        for task in 2 3 4 5
        do
            echo array_ele: 20 task: $task loss: $loss net: $net
            python main_pred.py --extractor_type resnet \
                                --resnet_type 34        \
                                --dataset_dir_name full_training_dataset_EEG_elec_${elec}_Subject_124    \
                                --log_path runs/res34_task${task}_batch_${batch}_${elec}_${loss}_${net}   \
                                --test_dataset generic_perf_test_dataset_EEG_elec_${elec}_Subject_124   \
                                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}_Subject_124  \
                                --EEG_elec $elec      \
                                --task $task    \
                                --batch_size $batch  \
                                --epochs 30  \
                                --no_save   \
                                --transform  standard,normal \
                                --loss_type $loss \
                                --net $net
        done
    done
done
