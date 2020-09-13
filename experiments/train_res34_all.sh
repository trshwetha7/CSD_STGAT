for task in 0 1 2 3 4
do
python main_pred.py --extractor_type resnet \
                    --resnet_type 34        \
                    --dataset_dir_name full_training_dataset_EEG_elec_20_Subject_124    \
                    --test_dataset generic_perf_test_dataset_EEG_elec_20_Subject_124 \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_20_Subject_124 \
                    --log_path runs/res34_task${task}_non_overlap_batch_70_20         \
                    --checkpoint_path checkpoints/res18_task${task}_non_overlap_batch_70_20      \
                    --EEG_elec 20         \
                    --task $task    \
                    --batch_size 70  \
                    --epochs 30
done
