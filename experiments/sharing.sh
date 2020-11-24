# Testing checkpoint
python main_lightning.py --task 0 \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_128 \
        --EEG_elec 128   \
        --test_only \
        --net gat \
        --update_avg_d \
        --n_neighb 10 \
        --checkpoint_path_load runs/elec128_task0_temp/epoch_val_loss=0.242.ckpt

# Testing checkpoint
python main_lightning.py --task 0 \
        --test_dataset patient_perf_mixed_dataset_EEG_elec_128 \
        --EEG_elec 128   \
        --test_only \
        --net gat \
        --update_avg_d \
        --n_neighb 10 \
        --checkpoint_path_load runs/elec128_task0_temp/epoch_val_loss=0.242.ckpt

# Testing checkpoint on partial test set
python main_lightning.py --task 0 \
        --test_dataset ../../../data_ready/ready_data/test_0_2_mixed_dataset_EEG_elec_20 \
        --EEG_elec 20   \
        --test_only \
        --net gat \
        --update_avg_d \
        --n_neighb 8 \
        --checkpoint_path_load runs/elec20_task0_temp/epoch_val_loss=0.253.ckpt
# Elec's: 8,7,8,10

# Transfer learning from checkpoint
python main_lightning.py --task 0 \
        --dataset_dir_name ../../../SD-II_preprocessed_epoched/train \
        --test_dataset ../../../SD-II_preprocessed_epoched/test  \
        --EEG_elec 19   \
        --custom_sensor_loc ../data_ready/sensor_locs_alphax_alphay_UPMC_19.mat \
        --temporal_label_only \
        --epochs 50 \
        --invalid_tail 1 \
        --subsampling 1 \
        --batch_size 40 \
        --update_avg_d \
        --preprocess_each_episode \
        --learning_rate 1e-5 \
        --checkpoint_path_save checkpoints/default \
        --checkpoint_path_load checkpoints/large/epoch_val_loss=0.311.ckpt \
        --readout_type mean \
        --weight_balancing \
        --transfer

# just train on real dataset
python main_lightning.py --task 0 \
        --dataset_dir_name ../../../data_ready/train \
        --test_dataset ../../../data_ready/test  \
        --EEG_elec 19   \
        --custom_sensor_loc ../data_ready/sensor_locs_alphax_alphay_UPMC_19.mat \
        --temporal_label_only \
        --subsampling 1 \
        --invalid_tail 1 \
        --layers 2 \
        --preprocess_each_episode \
        --extractor_type inception \
        --hiddens 128 \
        --epochs 50 \
        --batch_size 40 \
        --learning_rate 5e-5 \
        --checkpoint_path_save checkpoints/default \
        --n_neighb 6 \
        --weight_balancing \
        --readout_type mean

# Just train on simulated dataset
python main_lightning.py --task 0 \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_32 \
        --val_dataset generic_val_mixed_dataset_EEG_elec_32 \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_32  \
        --EEG_elec 32   \
        --net gat \
        --layers 2 \
        --extractor_type inception \
        --preprocess_each_episode \
        --hiddens 512 \
        --epochs 10 \
        --batch_size 40 \
        --learning_rate 1e-4 \
        --checkpoint_path_save checkpoints/large \
        --n_neighb 6 \
        --weight_balancing

# --checkpoint_path_load runs/elec32_task0_archive/elec32_task0_trial33_layer2_hid620_lr0.0001_netpna_extinception_wtdc0.0011_neigh5/checkpoint/epoch_val_loss\=0.182.ckpt      
# --checkpoint_path_load runs/elec20_task3_archive/elec20_task3_trial43_layer2_hid480_lr0.0001_netpna_extMS_resnet_wtdc0.0011_neigh8/checkpoint/epoch_val_loss\=1.679.ckpt
