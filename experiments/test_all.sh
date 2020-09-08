#!/bin/bash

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

