import os
base_path = "/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy"
os.chdir(base_path)

import math
import torch
from get_dataset import *
import torch.nn as nn
from modules.utils import get_loaders
import argparse
import sys
import torch.nn.init as init
import torch.nn.functional as F
from dgl.nn.pytorch import GraphConv, GATConv
from dgl.nn.pytorch.conv import ChebConv
from modules.utils import stack_batch_graph
from get_dataset import *
import matplotlib.pyplot as plt
import random
import numpy as np
from tqdm import tqdm
from modules.nets.swaroop_sep_nets import *


# Define # of electrodes being used
NUM_ELECTRODES = 20

# Set random seeds
def set_seed(seed=555):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensures reproducibility on CUDA (if needed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(seed=555)  # Or any integer of your choice


g_params = {
        'type': 'knn',
        'n_neighb': 3,
        'normalize': None,
        'threshold': 30,
        'self_loop': True,
        'hessian_param': None     
    }

episodes = list(range(-1))
dataset_params = {
    'dataset_dir': f'full_training_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
    'subsampling': 3,
    'preprocess_each_episode': False     
}

train_dataset = DatasetCSD(episode_lst=episodes,
                                   dataset_params=dataset_params,
                                   invalid_tail=80,   
                                   transform='normal',
                                   g_params=g_params,
                                   condense=False)

dataset_params = {
    'dataset_dir': f'generic_perf_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
    'subsampling': 3,
    'preprocess_each_episode': False     
}
test_dataset = DatasetCSD(episode_lst=episodes,
                                  dataset_params=dataset_params,
                                  invalid_tail=80,
                                  transform='normal',
                                  g_params=g_params,
                                  condense=False)

dataset_params = {
    'dataset_dir': f'generic_val_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
    'subsampling': 3,
    'preprocess_each_episode': False     
}
val_dataset = DatasetCSD(episode_lst = episodes,
                                  dataset_params = dataset_params,
                                  invalid_tail = 80,
                                  transform = 'normal',
                                  g_params = g_params,
                                    condense = False)   


# Transform datasets
train_dataset.transform_dataset(test_dataset, val_dataset) 
# test_dataset.transform_dataset(None, None)
datasets = [train_dataset, test_dataset, val_dataset]

# Load graph
DGL_g = train_dataset.get_dgl_graph()
# DGL_g = test_dataset.get_dgl_graph()

# Move graph to GPU (cuda)
DGL_g = DGL_g.to('cuda')

# args
# 13 bins:
# args = argparse.Namespace(
#     task=4,
#     test_only=False,
#     EEG_elec=NUM_ELECTRODES,
#     dataset_dir_name=f'full_training_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
#     val_dataset=f'generic_val_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
#     test_dataset=f'generic_perf_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
#     num_electrodes=NUM_ELECTRODES,
#     overlap_window = False,
#     step_feat = 290,
#     batch_size = 40,
#     heads = 9,
#     nhid = 128,
#     mlp_layers = 2,
#     stgat_blocks = 2,
#     timeblock_layer = 2,
#     readout_type = 'GlobalAttention',        
# )

# # 100 bins:
args = argparse.Namespace(
    task=4,
    test_only=False,
    EEG_elec=NUM_ELECTRODES,
    dataset_dir_name=f'full_training_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
    val_dataset=f'generic_val_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
    test_dataset=f'generic_perf_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
    num_electrodes=NUM_ELECTRODES,
    overlap_window=False,
    step_feat=290,             # Corrected: use 290 timesteps
    batch_size=40,             # Corrected: use 32
    heads=18,                  # Corrected: use 18 heads
    nhid=64,                   # Corrected: use 64 hidden units
    mlp_layers=2,              
    stgat_blocks=4,            # Corrected: use 4 STGAT blocks
    timeblock_layer=4,         # Corrected: 4 timeblock layers
    readout_type='GlobalAttention',  # Same
    dropout=0.5,               # Corrected: dropout = 0.5
    support_size=100,          # **Must add support_size=100 (bins)**
    weight_decay=0.0005,       # Added (optional but recommended)
    learning_rate=0.00025,     # Added (optional but recommended)
)

# args = argparse.Namespace(
#     task=4,
#     test_only=False,
#     EEG_elec=20,
#     dataset_dir_name='full_training_mixed_dataset_EEG_elec_20',
#     val_dataset='generic_val_mixed_dataset_EEG_elec_20',
#     test_dataset='generic_perf_mixed_dataset_EEG_elec_20',
#     num_electrodes=20,
#     overlap_window=False,
#     step_feat=100,             # <-- updated from 290 to 100
#     batch_size=32,             # <-- keep 32
#     heads=18,                  # <-- updated from 9 to 18
#     nhid=64,                   # <-- updated from 128 to 64
#     mlp_layers=2,
#     stgat_blocks=4,            # <-- updated from 2 to 4
#     timeblock_layer=4,         # <-- updated from 2 to 4
#     readout_type='GlobalAttention'
# )


# args = argparse.Namespace(
#     task=4,
#     test_only=False,
#     EEG_elec=NUM_ELECTRODES,
#     dataset_dir_name=f'full_training_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
#     val_dataset=f'generic_val_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
#     test_dataset=f'generic_perf_mixed_dataset_EEG_elec_{NUM_ELECTRODES}',
#     num_electrodes=NUM_ELECTRODES,
#     overlap_window = False,
#     step_feat = 290,
#     batch_size = 32,
#     heads = 18,
#     nhid = 64,
#     mlp_layers = 2,
#     stgat_blocks = 4,
#     timeblock_layer = 4,
#     readout_type = 'GlobalAttention',        
# )

# Get data loaders 
train_loader, test_loader, val_loader = get_loaders(args, datasets)

# Load model
# 13 bins
# model_path = f'checkpoints/width_est/{NUM_ELECTRODES}/reg/test/lightning_logs/version_30850061/checkpoints/epoch=20-step=6090.ckpt' # Use this

# model_path = f'checkpoints/width_est/{NUM_ELECTRODES}/reg/test/lightning_logs/version_30856981/checkpoints/epoch=6-step=7049.ckpt'
# model_path = f'checkpoints/width_est/{NUM_ELECTRODES}/reg/test/lightning_logs/version_30856981/checkpoints/epoch=5-step=1608.ckpt'


# 100 bins
model_path = f'checkpoints/width_est/{NUM_ELECTRODES}/reg/test/lightning_logs/version_30859106/checkpoints/epoch=19-step=4280.ckpt'
# model_path = f'checkpoints/width_est/{NUM_ELECTRODES}/reg/test/lightning_logs/version_30850061/checkpoints/epoch=6-step=7049.ckpt' # Use this
# model_path = f'checkpoints/width_est/{NUM_ELECTRODES}/reg/test/lightning_logs/version_30855841/checkpoints/epoch=9-step=8050.ckpt'
# model_path = f'checkpoints/width_est/{NUM_ELECTRODES}/reg/test/lightning_logs/version_30855841/checkpoints/epoch=21-step=4708.ckpt'

trainer = pl.Trainer(enable_checkpointing=False, logger=False, devices=1, accelerator='gpu', strategy='ddp')
model = end2end_single_task_v2.load_from_checkpoint(model_path, g=DGL_g, test_loader=test_loader)    


# Train data labels
train_data = []
train_labels = []
for i, batch in enumerate(train_loader):
    train_labels.append(batch[1].squeeze().tolist())
    train_data.append(batch[0].squeeze().tolist())

train_data = torch.tensor(train_data)
print('Train data', train_data.shape)
train_labels_data = torch.tensor(train_labels)


# Plot histogram for train data
plt.figure(figsize=(10, 6))
plt.hist(train_labels_data.reshape(-1).numpy(), bins=20, alpha=0.7, color='blue', label="Train data")
plt.title(f"Histogram of Width Labels - Train Data ({NUM_ELECTRODES} Electrodes)")
plt.xlabel("Width (cm)")
plt.ylabel("Frequency")
plt.legend(loc="upper right")
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/train_width_histogram.png", bbox_inches='tight', dpi=300)
plt.close()

# Validation data labels
val_data = []
val_labels = []
for i, batch in enumerate(val_loader):
    val_labels.append(batch[1].squeeze().tolist())
    val_data.append(batch[0].squeeze().tolist())

val_data = torch.tensor(val_data)
print('Val data', val_data.shape)
val_labels_data = torch.tensor(val_labels)

# Plot histogram for validation data
plt.figure(figsize=(10, 6))
plt.hist(val_labels_data.reshape(-1).numpy(), bins=20, alpha=0.7, color='green', label="Validation data")
plt.title(f"Histogram of Width Labels - Validation Data ({NUM_ELECTRODES} Electrodes)")
plt.xlabel("Width (cm)")
plt.ylabel("Frequency")
plt.legend(loc="upper right")
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/val_width_histogram.png", bbox_inches='tight', dpi=300)
plt.close()


# Test data labels
test_data = []
labels = []
for i, batch in enumerate(test_loader):
    labels.append(batch[1].squeeze().tolist())
    test_data.append(batch[0].squeeze().tolist())

test_data = torch.tensor(test_data)
print('Test data', test_data.shape)
labels_data = torch.tensor(labels)

# Plot histogram for test data
plt.figure(figsize=(10, 6))
plt.hist(labels_data.reshape(-1).numpy(), bins=20, alpha=0.7, color='red', label="Test data")
plt.title(f"Histogram of Width Labels - Test Data ({NUM_ELECTRODES} Electrodes)")
plt.xlabel("Width (cm)")
plt.ylabel("Frequency")
plt.legend(loc="upper right")
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/test_width_histogram.png", bbox_inches='tight', dpi=300)
plt.close()

# Function to save predictions to a file
def save_predictions(predictions, filename):
    torch.save(predictions, filename)
    print(f"Predictions saved to {filename}")

# Function to load predictions from a file
def load_predictions(filename):
    if os.path.exists(filename):
        print(f"Loading predictions from {filename}")
        return torch.load(filename)
    else:
        print(f"Prediction file {filename} not found.")
        return None

# Make predictions with saving and loading
def make_predictions(model, test_data, prediction_file, force_rerun=False):
    # Check if predictions already exist
    predictions = load_predictions(prediction_file)
    if predictions is not None and not force_rerun:
        # If predictions exist, return them without running inference
        return predictions
    else:
        # If predictions don't exist, make predictions and save them
        model = model.to('cuda')
        model.eval()  # Set the model to evaluation mode
        preds = []
        for batch in tqdm(test_data, desc='Inferencing on test data', leave=True):
            batch_cuda = batch.to('cuda')

            # Reshape if needed
            print('Before reshape:', batch_cuda.shape)
            if batch_cuda.ndim != 3:
                batch_cuda = batch_cuda.unsqueeze(1)  # Add channel dimension
            print('After reshape:', batch_cuda.shape)

            with torch.no_grad():
                output = model(batch_cuda)
                preds.append(output.cpu())

            del batch_cuda
            torch.cuda.empty_cache()

        preds_fin = torch.FloatTensor(torch.stack(preds))
        print(preds_fin.shape)

        # Take argmax
        pred_classes = torch.argmax(preds_fin, dim=2)
        print(pred_classes[0])

        # Define width bins (for width task)
        # width_bins = torch.tensor([0.5 + 0.5 * i for i in range(13)], device='cuda')
        width_bins = torch.tensor([0.5 + 0.06 * i for i in range(100)], device='cuda')
        predicted_widths = width_bins[pred_classes]
        print(predicted_widths[0])

        # Save predictions
        save_predictions(predicted_widths, prediction_file)

        return predicted_widths


# Plot ground truth labels
plt.figure(figsize=(20, 10))
# plt.plot(labels_data[0])
plt.plot(labels_data.reshape(-1), label='true')
plt.legend()
plt.title(f'Ground truth Width for {NUM_ELECTRODES} Electrodes')
plt.xlabel('batch_size * num_batches')
plt.ylabel('width (cm)')
plt.savefig(f"result_plots/{NUM_ELECTRODES}/ground_truth_width.png", bbox_inches='tight', dpi=300)
plt.close()


# Compute normalized error
def compute_normalized_error_iterative(true_widths, predicted_widths):
    errors = []

    # Iterate over batches
    for i in range(len(true_widths)):
        # Extract batch predictions and ground truth
        pred_batch = predicted_widths[i].to('cuda')
        true_batch = true_widths[i].to('cuda')

        # Compute normalized **absolute** error for the batch
        normalized_error = (torch.abs(true_batch - pred_batch) / true_batch) * 100

        # Append normalized errors for all elements in the batch
        errors.extend(normalized_error.tolist())

        # Clear memory
        del pred_batch, true_batch, normalized_error
        torch.cuda.empty_cache()

    # Convert errors list to a tensor
    errors_tensor = torch.tensor(errors)

    # Calculate aggregate metrics
    overall_mean_error = errors_tensor.mean().item()
    overall_std_error = errors_tensor.std().item()
    overall_se = overall_std_error / (len(errors_tensor) ** 0.5)

    print(f"Overall Mean Normalized Error: {overall_mean_error:.2f}%")
    print(f"Overall Standard Error: {overall_se:.2f}%")

    return overall_mean_error, overall_se, errors_tensor

print('----------- Overall Width Prediction -------------')
predicted_widths = make_predictions(model, test_data, f"predictions/predictions_width_{NUM_ELECTRODES}_100bins.pth")
print(f'Predictions Shape: {predicted_widths.shape}')

# Plot predictions vs ground truth
i = np.random.randint(0, len(labels_data))
plt.figure(figsize=(20, 5))
plt.plot(predicted_widths[i].cpu(), label='Pred', marker='o', color='r')
plt.plot(labels_data[i], label='True', marker='x', color='b')
plt.xlabel("Batch Index")
plt.ylabel("Speed Label (mm/min)")
plt.title('True vs Pred for sample {}'.format(i))
plt.legend()
plt.savefig(f"result_plots/{NUM_ELECTRODES}/preds_vs_gt_width.png", bbox_inches='tight', dpi=300)
plt.close()

mean_error, se, normalized_errors = compute_normalized_error_iterative(labels_data, predicted_widths)

# Visualize the normalized errors
plt.figure(figsize=(10, 5))
plt.hist(normalized_errors.numpy(), bins=20, color='blue', alpha=0.7, edgecolor='black')
plt.title(f'Width Estimation - Distribution of Normalized Errors (Iterative) for {NUM_ELECTRODES} Electrodes')
plt.xlabel('Normalized Error (%)')
plt.ylabel('Frequency')
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/distributions_normalized_errors_width.png", bbox_inches='tight', dpi=300)
plt.close()


### Replicate table 3 from original CSD-STGAT paper

# 1. Filter data
# Apply filters for the width ranges on the full data (preserve timesteps)
width_filter_1 = (labels_data >= 0.5) & (labels_data <= 2)
width_filter_2 = (labels_data >= 5) & (labels_data <= 6.5)

# Filter the test data while retaining the time dimension (50 timesteps)
filtered_data_1 = test_data[width_filter_1]  # [num_samples, 50, 20, 290]
filtered_data_2 = test_data[width_filter_2]  # [num_samples, 50, 20, 290]

# Filter the labels to match the filtered data
filtered_labels_1 = labels_data[width_filter_1]  # [num_samples]
filtered_labels_2 = labels_data[width_filter_2]  # [num_samples]

#### 0.5 - 2 cm ####
# 2. Make predictions
# Make predictions for the filtered data
print('----------- 0.5-2cm -------------')
predicted_widths_1 = make_predictions(model, filtered_data_1, f"predictions/predictions_width_{NUM_ELECTRODES}_0_5_to_2_100bins.pth")
print(f'Predictions Shape: {predicted_widths_1.shape}')

# 3. Plot results
# Plot predictions vs ground truth
# i = np.random.randint(0, len(filtered_labels_1))
plt.figure(figsize=(20, 5))
plt.plot(predicted_widths_1.cpu()[:100], label='Pred', marker='o', color='r')
plt.plot(filtered_labels_1[:100], label='True', marker='x', color='b')
plt.xlabel("Batch Index")
plt.ylabel("Width Label (cm)")
plt.title(f'Width Estimation - True vs Pred for {NUM_ELECTRODES} Electrodes (0.5 - 2 cm) - First 100 samples')
plt.legend()
plt.savefig(f"result_plots/{NUM_ELECTRODES}/preds_vs_gt_width_0_5_to_2.png", bbox_inches='tight', dpi=300)
plt.close()

# Compute the normalized error for the filtered data
mean_error_1, se_1, normalized_errors_1 = compute_normalized_error_iterative(filtered_labels_1, predicted_widths_1)

# Optionally, visualize the errors
plt.figure(figsize=(10, 5))
plt.hist(normalized_errors_1.numpy(), bins=20, color='blue', alpha=0.7, edgecolor='black')
plt.title(f'Width Estimation - Distribution of Normalized Errors for {NUM_ELECTRODES} Electrodes (0 - 2.5 cm)')
plt.xlabel('Normalized Error (%)')
plt.ylabel('Frequency')
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/distributions_normalized_errors_0_5_to_2_width.png", bbox_inches='tight', dpi=300)
plt.close()


#### 5 - 6.5 cm ####
# 2. Make predictions
print('----------- 5-6.5cm -------------')
predicted_widths_2 = make_predictions(model, filtered_data_2, f"predictions/predictions_width_{NUM_ELECTRODES}_5_to_6_5_100bins.pth")
print(f'Predictions Shape: {predicted_widths_2.shape}')

# 3. Plot results
# Plot predictions vs ground truth
# i = np.random.randint(0, len(filtered_labels_2))
plt.figure(figsize=(20, 5))
plt.plot(predicted_widths_2.cpu()[:100], label='Pred', marker='o', color='r')
plt.plot(filtered_labels_2[:100], label='True', marker='x', color='b')
plt.xlabel("Batch Index")
plt.ylabel("Width Label (cm)")
plt.title(f'Width Estimation - True vs Pred for {NUM_ELECTRODES} Electrodes (5 - 6.5 cm) - First 100 samples')
plt.legend()
plt.savefig(f"result_plots/{NUM_ELECTRODES}/preds_vs_gt_width_5_to_6_5.png", bbox_inches='tight', dpi=300)
plt.close()

# Compute the normalized error for the filtered data
mean_error_2, se_2, normalized_errors_2 = compute_normalized_error_iterative(filtered_labels_2, predicted_widths_2)

# Optionally, visualize the errors
plt.figure(figsize=(10, 5))
plt.hist(normalized_errors_2.numpy(), bins=20, color='blue', alpha=0.7, edgecolor='black')
plt.title(f'Width Estimation - Distribution of Normalized Errors for {NUM_ELECTRODES} Electrodes (5 - 6.5 cm)')
plt.xlabel('Normalized Error (%)')
plt.ylabel('Frequency')
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/distributions_normalized_errors_5_to_6_5_width.png", bbox_inches='tight', dpi=300)
plt.close()
