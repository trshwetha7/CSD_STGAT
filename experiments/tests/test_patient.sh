#!/bin/bash

#SBATCH -p GPU-small
#SBATCH -t 05:00:00
#SBATCH --gres=gpu:p100:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xujinl

# For p100, global attention, pna, 20 electrodes, use batch size of 40

source ~/.bashrc
conda activate CSD
if [[$0 -eq "checkpoints/res18_20"]]
then
    python main_pred.py --extractor_type resnet \
                        --dataset_dir_name full_train_mixed_dataset_EEG_elec_20_Subject_124 \
                        --test_dataset patient_general_test_dataset_EEG_elec_20_Subject_5 \
                        --val_dataset generic_val_mixed_dataset_EEG_elec_20_Subject_124 \
                        --EEG_elec 20 \
                        --readout_type GlobalAttention \
                        --epochs 10 \
                        --batch_size 40 \
                        --graph_type knn \
                        --patient -1 \
                        --test_only \
                        --subsampling 3 \
                        --step_feat 70 \
                        --log_path runs/res18_20_patient_test \
                        --checkpoint_path checkpoints/res18_20
elif [[$0 -eq "checkpoints/res18_diff_20"]]
    python main_pred.py --extractor_type resnet \
                        --dataset_dir_name full_train_mixed_dataset_EEG_elec_20_Subject_124 \
                        --test_dataset patient_general_test_dataset_EEG_elec_20_Subject_5 \
                        --val_dataset generic_val_mixed_dataset_EEG_elec_20_Subject_124 \
                        --EEG_elec 20 \
                        --readout_type GlobalAttention \
                        --epochs 10 \
                        --append_diff_feat \
                        --batch_size 40 \
                        --graph_type knn \
                        --patient -1 \
                        --test_only \
                        --subsampling 3 \
                        --step_feat 70 \
                        --log_path runs/res18_diff_20_patient_test \
                        --checkpoint_path checkpoints/res18_diff_20
elif [[$0 -eq "checkpoints/res18_diff_neighb_20"]]
    python main_pred.py --extractor_type resnet \
                        --dataset_dir_name full_train_mixed_dataset_EEG_elec_20_Subject_124 \
                        --test_dataset patient_general_test_dataset_EEG_elec_20_Subject_5 \
                        --val_dataset generic_val_mixed_dataset_EEG_elec_20_Subject_124 \
                        --EEG_elec 20 \
                        --readout_type GlobalAttention \
                        --epochs 10 \
                        --append_diff_feat \
                        --use_neighb_sampling \
                        --batch_size 40 \
                        --graph_type knn \
                        --patient -1 \
                        --test_only \
                        --subsampling 3 \
                        --step_feat 70 \
                        --log_path runs/res18_diff_neighb_20_patient_test \
                        --checkpoint_path checkpoints/res18_diff_neighb_20
fi
echo 'finished!'
exit
