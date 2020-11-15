
for elec in 20
do
        for task in 0
        do
                python search_hparams.py --task ${task} \
                        --dataset_dir_name full_training_mixed_dataset_EEG_elec_${elec} \
                        --test_dataset generic_perf_mixed_dataset_EEG_elec_${elec}  \
                        --val_dataset generic_val_mixed_dataset_EEG_elec_${elec}  \
                        --EEG_elec ${elec}   \
                        --batch_size 40 \
                        --epochs 100 \
                        --condensed_dataset
        done
done
