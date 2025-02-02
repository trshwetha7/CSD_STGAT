#!/bin/bash

# Splits the dataset
# TARGET_DIR='/home/alireza/Jennifer/CSD_graph_detection/Data/ready_data/full_training_mixed_dataset_EEG_elec_64'
# TRAIN_DIR="/home/alireza/swaroop_branch/CSD_graph_detection_STGAT-master/Data/ready_data/train_64"
# VAL_DIR="/home/alireza/swaroop_branch/CSD_graph_detection_STGAT-master/Data/ready_data/val_64"
# TEST_DIR="/home/alireza/swaroop_branch/CSD_graph_detection_STGAT-master/Data/ready_data/test_64"
TARGET_DIR='/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/Data/ready_data/full_training_mixed_dataset_EEG_elec_20'
TRAIN_DIR="/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/Data/ready_data/train_20"
VAL_DIR="/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/Data/ready_data/val_20"
TEST_DIR="/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/Data/ready_data/test_20"

mkdir -p "$TRAIN_DIR" "$VAL_DIR" "$TEST_DIR"

cd "$TARGET_DIR" || exit 1

sorted_files=($(ls -v *.mat | grep -v '^dist_mtx.mat$'))

# Calculate split counts
total_files=${#sorted_files[@]}
train_count=$((total_files * 6 / 10))  # 60%
val_count=$((total_files * 2 / 10))    # 20%
test_count=$((total_files - train_count - val_count))  # Remaining 20%

# Split into train, val, and test
train_files=("${sorted_files[@]:0:train_count}")
val_files=("${sorted_files[@]:train_count:val_count}")
test_files=("${sorted_files[@]:train_count+val_count}")

# Copy train files (no renaming needed)
for file in "${train_files[@]}"; do
    cp "$file" "$TRAIN_DIR/"
done

# Copy and renumber val files
counter=0
for file in "${val_files[@]}"; do
    cp "$file" "$VAL_DIR/$counter.mat"
    counter=$((counter + 1))
done

# Copy and renumber test files
counter=0
for file in "${test_files[@]}"; do
    cp "$file" "$TEST_DIR/$counter.mat"
    counter=$((counter + 1))
done

# take the dist_mtx.mat file from TARGET_DIR and copy it to all three directories
cp dist_mtx.mat "$TRAIN_DIR/"
cp dist_mtx.mat "$VAL_DIR/"
cp dist_mtx.mat "$TEST_DIR/"

echo "Chronological split complete. Files copied and renumbered."
