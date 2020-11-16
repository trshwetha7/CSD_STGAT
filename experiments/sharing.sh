# Testing checkpoint
python main_lightning.py --task 0 \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_20  \
        --EEG_elec 20   \
        --test_only \
        --transform normal \
        --checkpoint_path_load runs/elec20_task0_archive/elec20_task0_trial24_layer3_hid700_lr0.0000_netpna_extinception_wtdc0.0033_neigh5/checkpoint/epoch_val_loss\=0.264.ckpt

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
        --transform normal \
        --update_avg_d \
        --learning_rate 1e-5 \
        --checkpoint_path_save checkpoints/default \
        --checkpoint_path_load runs/elec20_task0_archive/elec20_task0_trial24_layer3_hid700_lr0.0000_netpna_extinception_wtdc0.0033_neigh5/checkpoint/epoch_val_loss\=0.264.ckpt \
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
        --extractor_type inception \
        --hiddens 128 \
        --epochs 50 \
        --batch_size 40 \
        --learning_rate 5e-5 \
        --transform normal \
        --checkpoint_path_save checkpoints/default \
        --n_neighb 6 \
        --weight_balancing \
        --readout_type mean

# Just train on simulated dataset
python main_lightning.py --task 0 \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
        --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_20  \
        --EEG_elec 20   \
        --subsampling 3 \
        --invalid_tail 80 \
        --layers 2 \
        --extractor_type inception \
        --hiddens 256 \
        --epochs 3 \
        --batch_size 40 \
        --learning_rate 1e-4 \
        --transform normal \
        --checkpoint_path_save checkpoints/large \
        --n_neighb 6 \
        --weight_balancing

# --checkpoint_path_load runs/elec32_task0_archive/elec32_task0_trial33_layer2_hid620_lr0.0001_netpna_extinception_wtdc0.0011_neigh5/checkpoint/epoch_val_loss\=0.182.ckpt      
# --checkpoint_path_load runs/elec20_task3_archive/elec20_task3_trial43_layer2_hid480_lr0.0001_netpna_extMS_resnet_wtdc0.0011_neigh8/checkpoint/epoch_val_loss\=1.679.ckpt
