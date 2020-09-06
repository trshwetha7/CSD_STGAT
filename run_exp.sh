#!/bin/bash

#SBATCH -p GPU-small
#SBATCH -t 05:00:00
#SBATCH --gres=gpu:p100:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xujinl

# For p100, global attention, pna, 20 electrodes, use batch size of 40

source ~/.bashrc
conda activate CSD
python main_pred.py --dataset_dir_name large_closer_mixed_dataset_EEG_elec_20_Subject_1 --EEG_elec 20 --end_to_end 2 --readout_type GlobalAttention --dataset_size 126 --batch_size 40 --graph_type knn
echo 'finished!'