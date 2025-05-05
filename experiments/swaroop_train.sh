#!/bin/bash

# cd /home/alireza/swaroop_branch/CSD_graph_detection_STGAT-master

cd /ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy

# source ~/.bashrc
# conda activate CSD

module load anaconda3
conda activate CSD

# python swaroop_main.py --task 3 \
#                     --dataset_dir_name full_training_mixed_dataset_EEG_elec_20     \
#                     --test_dataset generic_perf_mixed_dataset_EEG_elec_20   \
#                     --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
#                     --transform  standard \
#                     --epochs 30 \
#                     --EEG_elec 20 \
#                     --num_electrodes 20 \
#                     --checkpoint_path_save checkpoints/speed_regression/node_20_10192006 \
#                     --log_path checkpoints/speed_regression/node_20_10192006 \
#                     2>&1 | tee checkpoints/speed_regression/node_20_10192006.log



# python swaroop_main.py --task 3 \
#                     --dataset_dir_name full_training_mixed_dataset_EEG_elec_20     \
#                     --test_dataset generic_perf_mixed_dataset_EEG_elec_20   \
#                     --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
#                     --transform  standard \
#                     --epochs 40 \
#                     --step_feat 70 \
#                     --batch_size 100 \
#                     --step_ahead 15 \
#                     --EEG_elec 20 \
#                     --num_electrodes 20 \
#                     --checkpoint_path_save checkpoints/speed_regression/node_20_11031446 \
#                     --log_path checkpoints/speed_regression/node_20_11031446 \
#                     2>&1 | tee checkpoints/speed_regression/node_20_11031446.log


# increased step_feat 
# python swaroop_main.py --task 3 \
#                     --dataset_dir_name train_20 \
#                     --test_dataset test_32   \
#                     --val_dataset val_32 \
#                     --EEG_elec 32 \
#                     --transform  normal \
#                     --epochs 76 \
#                     --step_feat 290 \
#                     --batch_size 50 \
#                     --step_ahead 30 \
#                     --learning_rate 0.00025 \
#                     --heads 18 \
#                     --EEG_elec 64 \
#                     --stgat_blocks 4 \
#                     --timeblock_layer 4 \
#                     --num_electrodes 32 \
#                     --checkpoint_path_save checkpoints/speed_classif/v32/win290x50_27bins \
#                     --log_path checkpoints/speed_classif/v32/win290x50_27bins \
#                     2>&1 | tee checkpoints/speed_classif/v32/win290x50_27bins.log

# # classif
# python swaroop_main.py --task 3 \
#                     --dataset_dir_name train_20 \
#                     --test_dataset test_20   \
#                     --val_dataset val_20 \
#                     --EEG_elec 20 \
#                     --transform  normal \
#                     --epochs 76 \
#                     --step_feat 290 \
#                     --batch_size 50 \
#                     --step_ahead 30 \
#                     --learning_rate 0.00025 \
#                     --heads 18 \
#                     --nhid 64 \
#                     --stgat_blocks 4 \
#                     --timeblock_layer 4 \
#                     --num_electrodes 20 \
#                     --checkpoint_path_save checkpoints/speed_est/20/unshuffled/win290x50_100newbins \
#                     --log_path checkpoints/speed_est/20/unshuffled/win290x50_100newbins \
#                     2>&1 | tee checkpoints/speed_est/20/unshuffled/win290x50_100newbins.log



python swaroop_main.py --task 3 \
                    --dataset_dir_name train_20 \
                    --test_dataset test_20   \
                    --val_dataset val_20 \
                    --EEG_elec 20 \
                    --transform  normal \
                    --epochs 76 \
                    --step_feat 290 \
                    --batch_size 50 \
                    --step_ahead 30 \
                    --learning_rate 0.00025 \
                    --heads 18 \
                    --nhid 64 \
                    --stgat_blocks 4 \
                    --timeblock_layer 4 \
                    --num_electrodes 20 \
                    --checkpoint_path_save checkpoints/speed_est/20/unshuffled/test \
                    --log_path checkpoints/speed_est/20/unshuffled/test \
                    2>&1 | tee checkpoints/speed_est/20/unshuffled/test.log


# width estimation - is this the same as what Jennifer did? 
# why same name? Swaroop was testing manually later (in the notebooks), only needed to train model (everything else in notebook)
# width - created in order of widths (to capture full range, need full dataset)
# does not matter whether I put val or 'perf' as val_dataset
# python swaroop_main.py --task 4  \
#                     --dataset_dir_name train_20 \
#                     --test_dataset test_20   \
#                     --val_dataset val_20 \
#                     --EEG_elec 20 \
#                     --transform  normal \
#                     --epochs 100 \
#                     --step_feat 280 \
#                     --batch_size 32 \
#                     --weight_decay 0.0005 \
#                     --learning_rate 0.00025 \
#                     --heads 9 \
#                     --nhid 128 \
#                     --stgat_blocks 2 \
#                     --timeblock_layer 2 \
#                     --mlp_layers 2 \
#                     --num_electrodes 20 \
#                     --checkpoint_path_save checkpoints/width_est/20/reg/test \
#                     --log_path checkpoints/width_est/20/reg/test \
#                     2>&1 | tee checkpoints/width_est/20/reg/test.log

# python swaroop_main.py --task 4  \
#                     --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
#                     --test_dataset generic_perf_mixed_dataset_EEG_elec_20   \
#                     --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
#                     --EEG_elec 20 \
#                     --transform  normal \
#                     --epochs 100 \
#                     --step_feat 280 \
#                     --batch_size 32 \
#                     --weight_decay 0.0005 \
#                     --learning_rate 0.00025 \
#                     --heads 9 \
#                     --nhid 128 \
#                     --stgat_blocks 2 \
#                     --timeblock_layer 2 \
#                     --mlp_layers 2 \
#                     --num_electrodes 20 \
#                     --checkpoint_path_save checkpoints/width_est/20/reg/test \
#                     --log_path checkpoints/width_est/20/reg/test \
#                     2>&1 | tee checkpoints/width_est/20/reg/test.log


# Jennifer's CSD-STGAT paper:
python swaroop_main.py --task 4  \
                    --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
                    --test_dataset generic_perf_mixed_dataset_EEG_elec_20   \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
                    --EEG_elec 20 \
                    --transform  normal \
                    --epochs 100 \
                    --step_feat 290 \
                    --batch_size 40 \
                    --weight_decay 0.0005 \
                    --learning_rate 0.00025 \
                    --heads 18 \
                    --nhid 64 \
                    --stgat_blocks 4 \
                    --timeblock_layer 4 \
                    --mlp_layers 2 \
                    --num_electrodes 20 \
                    --dropout 0.5 \
                    --support_size 100 \
                    --checkpoint_path_save checkpoints/width_est/20/reg/test \
                    --log_path checkpoints/width_est/20/reg/test \
                    2>&1 | tee checkpoints/width_est/20/reg/test.log


python swaroop_main.py --task 4  \
                    --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
                    --test_dataset generic_perf_mixed_dataset_EEG_elec_20   \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
                    --EEG_elec 20 \
                    --transform normal \
                    --epochs 100 \
                    --step_feat 290 \
                    --batch_size 32 \
                    --weight_decay 0.0005 \
                    --learning_rate 0.00025 \
                    --heads 18 \
                    --nhid 64 \
                    --stgat_blocks 4 \
                    --timeblock_layer 4 \
                    --mlp_layers 2 \
                    --num_electrodes 20 \
                    --checkpoint_path_save checkpoints/width_est/20/reg/test \
                    --log_path checkpoints/width_est/20/reg/test \
                    2>&1 | tee checkpoints/width_est/20/reg/test.log


# python swaroop_main.py --task 4  \
#                     --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
#                     --test_dataset generic_perf_mixed_dataset_EEG_elec_20   \
#                     --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
#                     --EEG_elec 20 \
#                     --transform normal \
#                     --epochs 100 \
#                     --step_feat 100 \
#                     --batch_size 40 \
#                     --weight_decay 0.0005 \
#                     --learning_rate 0.00025 \
#                     --heads 18 \
#                     --nhid 64 \
#                     --stgat_blocks 4 \
#                     --timeblock_layer 4 \
#                     --mlp_layers 2 \
#                     --num_electrodes 20 \
#                     --checkpoint_path_save checkpoints/width_est/20/reg/test \
#                     --log_path checkpoints/width_est/20/reg/test \
#                     2>&1 | tee checkpoints/width_est/20/reg/test.log




# python swaroop_main.py --task 4  \
#                     --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
#                     --test_dataset generic_perf_mixed_dataset_EEG_elec_20   \
#                     --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
#                     --EEG_elec 20 \
#                     --transform normal \
#                     --epochs 100 \
#                     --step_feat 290 \
#                     --batch_size 32 \
#                     --weight_decay 0.0005 \
#                     --learning_rate 0.00025 \
#                     --heads 18 \
#                     --nhid 64 \
#                     --stgat_blocks 4 \
#                     --timeblock_layer 4 \
#                     --mlp_layers 2 \
#                     --num_electrodes 20 \
#                     --dropout 0.5 \
#                     --checkpoint_path_save checkpoints/width_est/20/reg/test \
#                     --log_path checkpoints/width_est/20/reg/test \
#                     2>&1 | tee checkpoints/width_est/20/reg/test.log


python swaroop_main.py --task 4 \
    --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
    --test_dataset generic_perf_mixed_dataset_EEG_elec_20 \
    --val_dataset generic_val_mixed_dataset_EEG_elec_20 \
    --EEG_elec 20 \
    --transform normal \
    --epochs 100 \
    --step_feat 290 \
    --batch_size 40 \
    --weight_decay 0.0005 \
    --learning_rate 0.00025 \
    --heads 18 \
    --nhid 64 \
    --stgat_blocks 4 \
    --timeblock_layer 4 \
    --mlp_layers 2 \
    --num_electrodes 20 \
    --dropout 0.5 \
    --checkpoint_path_save checkpoints/width_est/20/reg/test \
    --log_path checkpoints/width_est/20/reg/test \
    2>&1 | tee checkpoints/width_est/20/reg/test.log




# python swaroop_main.py --task 4  \
#                     --dataset_dir_name full_training_mixed_dataset_EEG_elec_32 \
#                     --test_dataset generic_perf_mixed_dataset_EEG_elec_32   \
#                     --val_dataset generic_val_mixed_dataset_EEG_elec_32 \
#                     --EEG_elec 32 \
#                     --transform  normal \
#                     --epochs 100 \
#                     --step_feat 280 \
#                     --batch_size 32 \
#                     --weight_decay 0.0005 \
#                     --learning_rate 0.00025 \
#                     --heads 9 \
#                     --nhid 128 \
#                     --stgat_blocks 2 \
#                     --timeblock_layer 2 \
#                     --mlp_layers 2 \
#                     --num_electrodes 32 \
#                     --checkpoint_path_save checkpoints/width_est/32/reg/test \
#                     --log_path checkpoints/width_est/32/reg/test \
#                     2>&1 | tee checkpoints/width_est/32/reg/test.log



# # origin estimation
# python swaroop_main.py --task 2  \
#                     --dataset_dir_name train_20 \
#                     --test_dataset test_20   \
#                     --val_dataset val_20 \
#                     --EEG_elec 20 \
#                     --transform  normal \
#                     --epochs 100 \
#                     --step_feat 130 \
#                     --batch_size 50 \
#                     --step_ahead 30 \
#                     --learning_rate 0.00015 \
#                     --heads 6 \
#                     --nhid 128 \
#                     --stgat_blocks 2 \
#                     --timeblock_layer 2 \
#                     --num_electrodes 20 \
#                     --checkpoint_path_save checkpoints/origin_est/quad/test \
#                     --log_path checkpoints/origin_est/quad/test \
#                     2>&1 | tee checkpoints/origin_est/quad/test.log


