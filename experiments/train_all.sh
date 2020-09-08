#!/bin/bash

# First train all networks
sbatch experiments/trains/train_resnet18_pna_knn_20_elec_diff_neighb_globalattn_win70_sub3.sh 0
sbatch experiments/trains/train_resnet18_pna_knn_20_elec_diff_no_neighb_globalattn_win70_sub3.sh 0
# sbatch trains/train_resnet18_pna_knn_20_elec_no_diff_no_neighb_globalattn_win70_sub3.sh 0 Already trained

for epoch in {1..5}
do
    sbatch experiments/trains/train_resnet18_pna_knn_20_elec_diff_neighb_globalattn_win70_sub3.sh $epoch
    sbatch experiments/trains/train_resnet18_pna_knn_20_elec_diff_no_neighb_globalattn_win70_sub3.sh $epoch
    sbatch experiments/trains/train_resnet18_pna_knn_20_elec_no_diff_no_neighb_globalattn_win70_sub3.sh $epoch
done