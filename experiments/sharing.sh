python main_lightning.py --task 0 \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_32 \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_32  \
        --EEG_elec 32   \
        --update_avg_d  \
        --test_only  \
        --checkpoint_path_load runs/elec32_task0_archive/elec32_task0_trial33_layer2_hid620_lr0.0001_netpna_extinception_wtdc0.0011_neigh5/checkpoint/epoch_val_loss\=0.182.ckpt

# --checkpoint_path_load runs/elec20_task3_archive/elec20_task3_trial43_layer2_hid480_lr0.0001_netpna_extMS_resnet_wtdc0.0011_neigh8/checkpoint/epoch_val_loss\=1.679.ckpt
# --checkpoint_path_load runs/elec20_task0_archive/elec20_task0_trial95_layer6_hid540_lr0.0001_netpna_extinception_wtdc0.0006_neigh9/checkpoint/epoch_val_loss\=0.182.ckpt