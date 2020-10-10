
for elec in 20
do
python search_hparams.py --task 0 \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}  \
        --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
        --EEG_elec ${elec}   \
        --epochs 10
done
