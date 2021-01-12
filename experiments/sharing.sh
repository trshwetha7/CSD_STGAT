# Testing checkpoint
python main_lightning.py --task 0 \
        --test_dataset /home/chris/With_NoCSD/ready_data/generic_perf_mixed_dataset_EEG_elec_32/ \
        --EEG_elec 32  \
        --test_only \
        --net gat \
        --update_avg_d \
        --transform standard \
        --n_neighb 3 \
        --batch_size 500 \
        --overlap_window \
        --checkpoint_path_load runs/elec32_task0_temp/epoch_val_loss=0.178.ckpt

# runs/elec20_task0_temp/epoch_val_loss=0.181.ckpt 7 
# runs/elec32_task0_temp/epoch_val_loss=0.178.ckpt 9 Trial 71, lr=1.5e-5, hid=464, layers=2, wtdc=7.86e-4
# runs/elec64_task0_temp/epoch_val_loss=0.170.ckpt 10
# runs/elec128_task0_temp/epoch_val_loss=0.168.ckpt 25 
# runs/elec256_task0_temp/epoch_val_loss=0.154.ckpt 40 Trial 9, lr=1.8e-5, hid=624, layers=2, wtdc=1.5e-3

# Testing checkpoint patient generalization
python main_lightning.py --task 0 \
        --test_dataset patient_perf_mixed_dataset_EEG_elec_256 \
        --EEG_elec 256   \
        --test_only \
        --net gat \
        --transform standard \
        --update_avg_d \
        --n_neighb 40 \
        --checkpoint_path_load runs/elec256_task0_temp/epoch_val_loss=0.154.ckpt

python main_lightning.py --task 0 \
        --test_dataset /home/chris/data_ready/ready_data_64 \
        --EEG_elec 64   \
        --test_only \
        --net gat \
        --transform standard \
        --update_avg_d \
        --n_neighb 10 \
        --checkpoint_path_load runs/elec64_task0_temp/epoch_val_loss=0.170.ckpt
#64 generalization data is in /home/chris/data_ready/ready_data_64

# Testing checkpoint on partial range test set
python main_lightning.py --task 0 \
        --test_dataset ../../../data_ready/ready_data/test_5_6_mixed_dataset_EEG_elec_256 \
        --EEG_elec 256   \
        --test_only \
        --transform standard \
        --net gat \
        --update_avg_d \
        --n_neighb 3 \
        --checkpoint_path_load runs/elec256_task0_temp/epoch_val_loss=0.154.ckpt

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
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_256 \
        --val_dataset generic_val_mixed_dataset_EEG_elec_256 \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_256  \
        --EEG_elec 32   \
        --net gat \
        --layers 2 \
        --hiddens 512 \
        --extractor_type MS_resnet \
        --preprocess_each_episode \
        --epochs 10 \
        --batch_size 40 \
        --learning_rate 1.5e-4 \
        --checkpoint_path_save checkpoints/large \
        --n_neighb  \
        --transform standard \
        --weight_balancing

# --checkpoint_path_load runs/elec32_task0_archive/elec32_task0_trial33_layer2_hid620_lr0.0001_netpna_extinception_wtdc0.0011_neigh5/checkpoint/epoch_val_loss\=0.182.ckpt      
# --checkpoint_path_load runs/elec20_task3_archive/elec20_task3_trial43_layer2_hid480_lr0.0001_netpna_extMS_resnet_wtdc0.0011_neigh8/checkpoint/epoch_val_loss\=1.679.ckpt
