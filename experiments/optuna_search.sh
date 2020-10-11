task=0 # Change me
elec=20 # Change me

python search_hparams.py --task ${task} \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}  \
        --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
        --EEG_elec ${elec}   \
        --epochs 10
