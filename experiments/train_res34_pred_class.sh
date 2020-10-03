#!/bin/bash

for elec in 64
do
    if [ $elec -eq 20 ]
    then 
    batch=50
    elif [ $elec -eq 32 ]
    then 
    batch=35
    else
    batch=20 # Not true!
    fi

    # Train est
    for net in pna MLP
    do
        if [ "$net" == "MLP" ]
        then
        lr=0.000125
        else
        lr=0.00025
        fi
        for task in 0 1
        do
            echo array_ele: $elec task: $task lr: $lr net: $net
            python main_pred.py --extractor_type resnet \
                                --resnet_type 18        \
                                --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec}    \
                                --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}   \
                                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec} \
                                --log_path runs/res18_task${task}_batch_${batch}_${elec}_${net}_pretrain   \
                                --checkpoint_path checkpoints/res_task${task}_batch_${batch}_EEG_elec_${elec}_${net} \
                                --EEG_elec $elec      \
                                --task $task    \
                                --batch_size $batch  \
                                --epochs 20  \
                                --transform  standard,normal \
                                --lr $lr \
                                --half_size \
                                --net $net
        done
    done
done
