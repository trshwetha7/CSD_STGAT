# Pretraining example. When loading pretrained model, will automatically select the hyperparameters. Need to specify 
# temporal_label_only to add an aggregation layer to it.
elec=20
python main_lightning.py  --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
                        --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}  \
                        --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
                        --EEG_elec 20    \
                        --log_path runs/default    \
                        --resume_training \
                        --checkpoint_path_load runs/elec20_task0_archive/elec20_task0_trial48_layer2_hid524_lr0.7741_netpna_extMS_resnet_wtdc0.0005_neigh7/checkpoint/epoch_val_loss=0.528.ckpt \
                        --checkpoint_path_save runs/default     \
                        --temporal_label_only   \
                        --task 0    \
                        --batch_size 20