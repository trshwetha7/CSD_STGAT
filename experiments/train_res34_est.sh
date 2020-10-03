#!/bin/bash

for elec in 64
do
    if [ $elec -eq 20 ]
    then 
    batch=50
    elif [ $elec -eq 32 ]
    then 
    batch=25
    else
    batch=20 # Not true!
    fi
    # Train est
    for net in pna MLP
    do
        for task in 2 3 4 5
        do
            login to 
            while [ squeue -u xujinl | grep -q 'GPU-small' ]
            do
            done
            echo array_ele: $elec task: $task net: $net
            interact -p GPU-small --gres=gpu:p100:1 -t=08:00:00
            conda activate CSD
            python main_pred.py --extractor_type resnet \
                                --resnet_type 34        \
                                --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec}     \
                                --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}   \
                                --val_dataset generic_val_mixed_dataset_EEG_elec_${elec} \
                                --log_path runs/res34_task${task}_batch_${batch}_${elec}_${net}_pretrain  \
                                --checkpoint_path checkpoints/res_task${task}_batch_${batch}_EEG_elec_${elec}_${net} \
                                --EEG_elec $elec \
                                --task $task    \
                                --batch_size $batch  \
                                --epochs 20  \
                                --transform  standard,normal \
                                --half_size \
                                --net $net
            exit
        done
    done
done

python main_pred.py --extractor_type resnet \
                    --resnet_type 34        \
                    --dataset_dir_name full_training_mixed_dataset_EEG_elec_20     \
                    --test_dataset generic_perf_mixed_dataset_EEG_elec_20   \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
                    --log_path runs/res34_task2_batch_50_20_pna_pretrain  \
                    --checkpoint_path checkpoints/res_task2_batch_50_EEG_elec_20_pna \
                    --EEG_elec 20 \
                    --task 2    \
                    --batch_size 50  \
                    --epochs 20  \
                    --transform  standard,normal \
                    --half_size \
                    --net pna \
                    --support_size 40