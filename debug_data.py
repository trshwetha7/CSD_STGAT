# debug_data.py
import os
import sys

sys.path.insert(0, '/Users/krushna/CSD_STGAT')
os.chdir('/Users/krushna/CSD_STGAT')

LOCAL_DATA_PATH = "/Users/krushna/CSD_STGAT/Data/CSD_STGAT/full_training_mixed_dataset_EEG_elec_20"

from scipy.io import loadmat
import numpy as np
from collections import Counter

speeds = []
widths = []
subjects = []

for fname in sorted(os.listdir(LOCAL_DATA_PATH)):
    if not fname.endswith('.mat'):
        continue
    data = loadmat(os.path.join(LOCAL_DATA_PATH, fname))
    speeds.append(float(data['speed_CSD'].flat[0]))
    widths.append(float(data['width'].flat[0]))
    subjects.append(int(data['subject_id'].flat[0]))

speeds  = np.array(speeds)
widths  = np.array(widths)
subjects = np.array(subjects)

# How many files per speed value?
print("=== Files per speed value ===")
speed_counts = Counter(speeds)
for s in sorted(speed_counts):
    print(f"  {s:.4f} mm/min → {speed_counts[s]} files")

print()
# How many files per width value?
print("=== Files per width value ===")
width_counts = Counter(widths)
for w in sorted(width_counts):
    print(f"  {w:.1f} cm → {width_counts[w]} files")

print()
# How many subjects?
print("=== Subject distribution ===")
print(f"  Unique subjects: {sorted(np.unique(subjects))}")
print(f"  Files per subject: {Counter(subjects)}")

print()
# Speed × Width combinations
print("=== Speed × Width coverage ===")
combos = list(zip(speeds, widths))
combo_counts = Counter(combos)
print(f"  Total unique (speed, width) combos: {len(combo_counts)}")
print(f"  Max files for one combo: {max(combo_counts.values())}")
print(f"  Min files for one combo: {min(combo_counts.values())}")