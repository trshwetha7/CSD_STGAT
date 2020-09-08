#!/bin/bash

# First train all networks
sbatch trains/train_resnet18_pna_knn_20_elec_diff_neighb_globalattn_win70_sub3.sh 0
sbatch trains/train_resnet18_pna_knn_20_elec_diff_no_neighb_globalattn_win70_sub3.sh 0
# sbatch trains/train_resnet18_pna_knn_20_elec_no_diff_no_neighb_globalattn_win70_sub3.sh 0 Already trained

for epoch in {1..5}
    sbatch trains/train_resnet18_pna_knn_20_elec_diff_neighb_globalattn_win70_sub3.sh $epoch
    sbatch trains/train_resnet18_pna_knn_20_elec_diff_no_neighb_globalattn_win70_sub3.sh $epoch
    sbatch trains/train_resnet18_pna_knn_20_elec_no_diff_no_neighb_globalattn_win70_sub3.sh $epoch

Field_Separator=$IFS
IFS=,

# Then test networks
models = "checkpoints/res18_20, checkpoints/res18_diff_20, checkpoints/res18_diff_neighb_20"

for checkpoint in $models; 
do
    # Test on generic
    sbatch tests/test_generic.sh $checkpoint
    # Test on narrow
    sbatch tests/test_narrow.sh $checkpoint
    # Test on patient generalization
    sbatch tests/test_patient.sh $checkpoint
done

