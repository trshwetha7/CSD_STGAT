#!/bin/bash

#SBATCH -p GPU-small
#SBATCH -t 02:00:00
#SBATCH --gres=gpu:p100:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xujinl

# For p100, global attention, pna, 20 electrodes, use batch size of 40

source ~/.bashrc
conda activate CSD
python main_pred.py --extractor_type inception \
                    --dataset_dir_name full_train_mixed_dataset_EEG_elec_20_Subject_124 \
                    --EEG_elec 20 \
                    --net MLP \
                    --readout_type GlobalAttention \
                    --append_diff_feat \
                    --batch_size 80 \
                    --pred_hiddens 256 \
                    --pred_layers 3 \
                    --est_hiddens 256 \
                    --est_layers 3 \
                    --graph_type knn \
                    --patient -1 \
                    --train_only \
                    --subsampling 3 \
                    --step_feat 70 \
                    --resume_training \
                    --log_path runs/inception_diff_20 \
                    --checkpoint_path checkpoints/inception_diff_20

echo 'finished!'
exit
