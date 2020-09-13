# Generic test
for task in 0 1 2 3 4
do
python main_pred.py --extractor_type resnet \
                    --resnet_type 34        \
                    --dataset_dir_name full_train_mixed_dataset_EEG_elec_20_Subject_124    \
                    --log_path runs/res34_task${task}_non_overlap_batch_70_20_generic_test         \
                    --checkpoint_path checkpoints/res18_task${task}_non_overlap_batch_70_20      \
                    --test_dataset generic_perf_test_dataset_EEG_elec_20_Subject_124   \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_20_Subject_124  \
                    --EEG_elec 20         \
                    --task $task    \
                    --batch_size 70  \
                    --test_only \
                    --epochs 50
done
# Narrow test
for task in 0 1 2 3 4
do
python main_pred.py --extractor_type resnet \
                    --resnet_type 34        \
                    --dataset_dir_name full_train_mixed_dataset_EEG_elec_20_Subject_124    \
                    --log_path runs/res34_task${task}_non_overlap_batch_70_no_sub_20_narrow_test         \
                    --checkpoint_path checkpoints/res18_task${task}_non_overlap_batch_70_no_sub_20      \
                    --test_dataset narrow_test_mixed_dataset_EEG_elec_20_Subject_124   \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_20_Subject_124  \
                    --EEG_elec 20         \
                    --task $task    \
                    --batch_size 70  \
                    --test_only \
                    --epochs 50  
done
# Patient test
for task in 0 1 2 3 4
do
python main_pred.py --extractor_type resnet \
                    --resnet_type 34        \
                    --dataset_dir_name full_train_mixed_dataset_EEG_elec_20_Subject_124    \
                    --log_path runs/res34_task${task}_non_overlap_batch_70_no_sub_20_patient_test         \
                    --checkpoint_path checkpoints/res18_task${task}_non_overlap_batch_70_no_sub_20      \
                    --test_dataset patient_general_test_dataset_EEG_elec_20_Subject_5   \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_20_Subject_124  \
                    --EEG_elec 20         \
                    --task $task    \
                    --batch_size 70  \
                    --test_only \
                    --epochs 50  
done
