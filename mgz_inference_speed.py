import os
base_path = "/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy"
os.chdir(base_path)

import math
import torch
from checkpoints.get_dataset import *
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from dgl.nn.pytorch import GraphConv, GATConv
from dgl.nn.pytorch.conv import ChebConv
from modules.utils import stack_batch_graph
from checkpoints.get_dataset import *
import matplotlib.pyplot as plt
import argparse
import sys
from modules.utils import get_loaders
from modules.nets.swaroop_sep_nets import *
import random
import numpy as np
from tqdm import tqdm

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

set_seed(555)  # Or any integer of your choice

# Define params (default data loading setup)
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
    'dataset_dir': f'train_{NUM_ELECTRODES}',
    'subsampling': 3,
    'preprocess_each_episode': False     
}

# Load datasets
train_dataset = DatasetCSD(episode_lst=episodes,
                                   dataset_params=dataset_params,
                                   invalid_tail=80,   
                                   transform='normal',
                                   g_params=g_params,
                                   condense=False)

dataset_params = {
    'dataset_dir': f'test_{NUM_ELECTRODES}',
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
    'dataset_dir': f'val_{NUM_ELECTRODES}',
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
datasets = [train_dataset, test_dataset, val_dataset]

# test_dataset.file_dict['']

# Load graph
DGL_g = train_dataset.get_dgl_graph()

# Move graph to GPU (cuda)
DGL_g = DGL_g.to('cuda')

# args
args = argparse.Namespace(
    task=3,
    test_only=False,
    EEG_elec=NUM_ELECTRODES, # not used in speed or width
    dataset_dir_name=f'train_{NUM_ELECTRODES}',
    test_dataset=f'test_{NUM_ELECTRODES}',
    num_electrodes=NUM_ELECTRODES, # used for instantiating STGAT graph
    overlap_window = False,
    step_feat = 290,
    batch_size = 50,
    heads = 18,
    nhid = 64,
    stgat_blocks = 4,
    timeblock_layer = 4,
    readout_type = 'GlobalAttention',        
)

# Get data loaders 
# TODO: figure out how we could include BOTH speed and width in the same batch data!
# get_loaders, modify_pred_dataset
train_loader, test_loader, val_loader = get_loaders(args, datasets)
print(len(train_loader), len(test_loader), len(val_loader))

# Define speed bins
speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)])
print(len(speed_bins))
print(speed_bins)


# Load model
model_path = f'{base_path}/checkpoints/speed_est/{NUM_ELECTRODES}/unshuffled/win290x50_25newbins/lightning_logs/version_30736973/checkpoints/epoch=24-step=2875.ckpt'
# model_path = f'{base_path}/checkpoints/speed_est/{NUM_ELECTRODES}/unshuffled/win290x50_25newbins/epoch_val_loss=0.000.ckpt'
trainer = pl.Trainer(enable_checkpointing=False, logger=False, devices=1, accelerator='gpu', strategy='ddp')
model = end2end_single_task_v2.load_from_checkpoint(model_path, g=DGL_g, test_loader=test_loader)


def speed_to_class(self, speed):
    speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)], device=speed.device)
    return torch.argmin(torch.abs(speed.unsqueeze(1) - speed_bins), dim=1)
  

# Load test and labels data
test_data = []
labels = []
width_labels = []
for i, batch in enumerate(test_loader): # TODO: Logic is INCORRECT!!!
    label = batch[1][0]
    width = batch[1][1]
    labels.append(label.squeeze().tolist())
    width_labels.append(width.squeeze().tolist())
    test_data.append(batch[0].squeeze().tolist())

test_data = torch.tensor(test_data)
print('Test data', test_data.shape)
labels_data = torch.tensor(labels)
width_labels_data = torch.tensor(width_labels)


# Plot ground truth labels
plt.figure(figsize=(20, 4))
plt.plot(labels_data.reshape(-1), label='true')
plt.legend()
plt.title(f'Ground truth Speed for {NUM_ELECTRODES} Electrodes')
plt.xlabel('batch_size * num_batches')
plt.ylabel('speed (mm/min)')
plt.savefig(f"result_plots/{NUM_ELECTRODES}/ground_truth_speed.png", bbox_inches='tight', dpi=300)
plt.close()


# Train data labels
train_data = []
train_labels = []
for i, batch in enumerate(train_loader):
    label = batch[1][0]
    train_labels.append(label.squeeze().tolist())
    train_data.append(batch[0].squeeze().tolist())

train_data = torch.tensor(train_data)
train_labels_data = torch.tensor(train_labels)

# Plot histogram for train data
plt.figure(figsize=(10, 6))
plt.hist(train_labels_data.reshape(-1).numpy(), bins=20, alpha=0.7, color='blue', label="Train data")
plt.title(f"Histogram of Speed Labels - Train Data ({NUM_ELECTRODES} Electrodes)")
plt.xlabel("Speed (mm/min)")
plt.ylabel("Frequency")
plt.legend(loc="upper right")
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/train_speed_histogram.png", bbox_inches='tight', dpi=300)
plt.close()

# Validation data labels
val_data = []
val_labels = []
for i, batch in enumerate(val_loader):
    label = batch[1][0]
    val_labels.append(label.squeeze().tolist())
    val_data.append(batch[0].squeeze().tolist())

val_data = torch.tensor(val_data)
val_labels_data = torch.tensor(val_labels)

# Plot histogram for validation data
plt.figure(figsize=(10, 6))
plt.hist(val_labels_data.reshape(-1).numpy(), bins=20, alpha=0.7, color='green', label="Validation data")
plt.title(f"Histogram of Speed Labels - Validation Data ({NUM_ELECTRODES} Electrodes)")
plt.xlabel("Speed (mm/min)")
plt.ylabel("Frequency")
plt.legend(loc="upper right")
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/val_speed_histogram.png", bbox_inches='tight', dpi=300)
plt.close()

# Plot histogram for test data
plt.figure(figsize=(10, 6))
plt.hist(labels_data.reshape(-1).numpy(), bins=20, alpha=0.7, color='red', label="Test data")
plt.title(f"Histogram of Speed Labels - Test Data ({NUM_ELECTRODES} Electrodes)")
plt.xlabel("Speed (mm/min)")
plt.ylabel("Frequency")
plt.legend(loc="upper right")
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/test_speed_histogram.png", bbox_inches='tight', dpi=300)
plt.close()


# Make predictions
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
def make_predictions(model, test_data, prediction_file, force_rerun=True):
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
            
            # Reshape the input to match the expected shape (batch_size, 1, num_features)
            print('Before reshape:', batch_cuda.shape)
            if batch_cuda.ndim != 3:
                batch_cuda = batch_cuda.unsqueeze(1)  # Adding a channel dimension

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
        speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)], device='cuda')
        predicted_speeds = speed_bins[pred_classes]
        print(predicted_speeds[0])

        # Save predictions to file
        save_predictions(predicted_speeds, prediction_file)

        return predicted_speeds

print('----------- Overall -------------')
predicted_speeds = make_predictions(model, test_data, f"predictions/predictions_speed_{NUM_ELECTRODES}_new.pth" )
print(f'Predictions Shape: {predicted_speeds.shape}')

# Plot predictions vs ground truth
i = np.random.randint(0, len(labels_data))
plt.figure(figsize=(20, 5))
plt.plot(predicted_speeds[i].cpu(), label='Pred', marker='o', color='r')
plt.plot(labels_data[i], label='True', marker='x', color='b')
plt.xlabel("Batch Index")
plt.ylabel("Speed Label (mm/min)")
plt.title(f'Speed Estimation - True vs Pred for {NUM_ELECTRODES} Electrodes , sample {i}')
plt.legend()
plt.savefig(f"result_plots/{NUM_ELECTRODES}/preds_vs_gt_speed.png", bbox_inches='tight', dpi=300)
plt.close()


# Compute normalized error
def compute_normalized_error_iterative(true_speeds, predicted_speeds):
    errors = []
    
    # Iterate over batches
    for i in range(len(true_speeds)):
        # Extract batch predictions and ground truth
        pred_batch = predicted_speeds[i].to('cuda')
        true_batch = true_speeds[i].to('cuda')
        
        # print(f"Batch {i+1}:")
        # print(f"Predicted Speeds Shape: {pred_batch.shape}, True Speeds Shape: {true_batch.shape}")
        # print("Predicted Speeds:\n", pred_batch)
        # print("True Speeds:\n", true_batch)
        
        # Compute normalized error for the batch
        normalized_error = (torch.abs(true_batch - pred_batch) / true_batch) * 100
        # print("Normalized Error for Batch:\n", normalized_error)
        
        # Compute the mean normalized error for the batch
        batch_mean_error = normalized_error.mean().item()
        # print(f"Batch Mean Normalized Error: {batch_mean_error:.2f}%")
        
        # Append normalized errors for all elements in the batch
        errors.extend(normalized_error.tolist())
        # print("-" * 30)
        # clear memory
        del pred_batch, true_batch, normalized_error
        torch.cuda.empty_cache()

    # Convert errors list to a tensor
    errors_tensor = torch.tensor(errors)
    
    # Calculate aggregate metrics
    overall_mean_error = errors_tensor.mean().item()
    # print(errors_tensor.shape)
    overall_std_error = errors_tensor.std().item()
    overall_se = overall_std_error / (len(errors_tensor) ** 0.5)
    
    print(f"Overall Mean Normalized Error: {overall_mean_error:.2f}%")
    print(f"Overall Standard Error: {overall_se:.2f}%")
    
    return overall_mean_error, overall_se, errors_tensor


mean_error, se, normalized_errors = compute_normalized_error_iterative(labels_data, predicted_speeds)

# Visualize the normalized errors
plt.figure(figsize=(10, 5))
plt.hist(normalized_errors.numpy(), bins=20, color='blue', alpha=0.7, edgecolor='black')
plt.title(f'Speed Estimation - Distribution of Normalized Errors (Iterative) for {NUM_ELECTRODES} Electrodes')
plt.xlabel('Normalized Error (%)')
plt.ylabel('Frequency')
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/distributions_normalized_errors_speed.png", bbox_inches='tight', dpi=300)
plt.close()

### Replicate table 3 from original CSD-STGAT paper

# 1. Filter data
# Apply filters for the width ranges on the full data (preserve timesteps)
width_filter_1 = (width_labels_data >= 0.5) & (width_labels_data <= 2)
width_filter_2 = (width_labels_data >= 5) & (width_labels_data <= 6.5)

# Filter the test data while retaining the time dimension
filtered_data_1 = test_data[width_filter_1] # [num_samples, 50, 20, 290]
filtered_data_2 = test_data[width_filter_2] # [num_samples, 50, 20, 290]

# Filter the labels (true speeds) to match the filtered data
filtered_labels_1 = labels_data[width_filter_1] # [num_samples]
filtered_labels_2 = labels_data[width_filter_2] # [num_samples]

print(f"Width Range 0.5–2.0 cm: {width_filter_1.sum().item()} samples")
print(f"Width Range 5.0–6.5 cm: {width_filter_2.sum().item()} samples")

# print('Labeled data:', labels_data)
# print('Filtered data 1:', filtered_labels_1)
# print('Filtered data 2:', filtered_labels_2)

# # Verify the shapes
# print(f"Test Data Shape: {test_data.shape}")  # Should be [32, 50, 20, 290]
# print(f"Filtered Data Shape (0.5-2cm): {filtered_data_1.shape}")  # Should be [num_samples, 50, 20, 290]
# print(f"Filtered Data Shape (5-6.5cm): {filtered_data_2.shape}")  # Should be [num_samples, 50, 20, 290]
# print(f"Labeled Data Shape: {labels_data.shape}")  # Should be [32, 50]
# print(f"Filtered Labels Shape (0.5-2cm): {filtered_labels_1.shape}")  # [num_samples]
# print(f"Filtered Labels Shape (5-6.5cm): {filtered_labels_2.shape}")  # [num_samples]


#### 0.5 - 2 cm ####
# 2. Make predictions
# Make predictions for the filtered data
print('----------- 0.5-2cm -------------')
predicted_speeds_1 = make_predictions(model, filtered_data_1,  f"predictions/predictions_speed_{NUM_ELECTRODES}_0_5_to_2_new.pth")
print(f'Predictions Shape: {predicted_speeds_1.shape}')

# 3. Plot results
# Plot predictions vs ground truth
# i = np.random.randint(0, len(filtered_labels_1))
plt.figure(figsize=(20, 5))
plt.plot(predicted_speeds_1.cpu()[:100], label='Pred', marker='o', color='r')
plt.plot(filtered_labels_1[:100], label='True', marker='x', color='b')
plt.xlabel("Batch Index")
plt.ylabel("Speed Label (mm/min)")
plt.title(f'Speed Estimation - True vs Pred for {NUM_ELECTRODES} Electrodes (0.5 - 2 cm) - First 100 samples')
plt.legend()
plt.savefig(f"result_plots/{NUM_ELECTRODES}/preds_vs_gt_speed_0_5_to_2.png", bbox_inches='tight', dpi=300)
plt.close()

# Compute the normalized error for the filtered data
mean_error_1, se_1, normalized_errors_1 = compute_normalized_error_iterative(filtered_labels_1, predicted_speeds_1)

# Optionally, visualize the errors
plt.figure(figsize=(10, 5))
plt.hist(normalized_errors_1.numpy(), bins=20, color='blue', alpha=0.7, edgecolor='black')
plt.title(f'Speed Estimation - Distribution of Normalized Errors for {NUM_ELECTRODES} Electrodes (0 - 2.5 cm)')
plt.xlabel('Normalized Error (%)')
plt.ylabel('Frequency')
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/distributions_normalized_errors_0_5_to_2.png", bbox_inches='tight', dpi=300)
plt.close()


#### 5 - 6.5 cm ####
# 2. Make predictions
print('----------- 5-6.5cm -------------')
predicted_speeds_2 = make_predictions(model, filtered_data_2,  f"predictions/predictions_speed_{NUM_ELECTRODES}_5_to_6_5_new.pth")
print(f'Predictions Shape: {predicted_speeds_2.shape}')

# 3. Plot results
# Plot predictions vs ground truth
# i = np.random.randint(0, len(filtered_labels_2))
plt.figure(figsize=(20, 5))
plt.plot(predicted_speeds_2.cpu()[:100], label='Pred', marker='o', color='r')
plt.plot(filtered_labels_2[:100], label='True', marker='x', color='b')
plt.xlabel("Batch Index")
plt.ylabel("Speed Label (mm/min)")
plt.title(f'Speed Estimation - True vs Pred for {NUM_ELECTRODES} Electrodes (5 - 6.5 cm) - First 100 samples')
plt.legend()
plt.savefig(f"result_plots/{NUM_ELECTRODES}/preds_vs_gt_speed_5_to_6_5.png", bbox_inches='tight', dpi=300)
plt.close()

# Compute the normalized error for the filtered data
mean_error_2, se_2, normalized_errors_2 = compute_normalized_error_iterative(filtered_labels_2, predicted_speeds_2)

# Optionally, visualize the errors
plt.figure(figsize=(10, 5))
plt.hist(normalized_errors_2.numpy(), bins=20, color='blue', alpha=0.7, edgecolor='black')
plt.title(f'Speed Estimation - Distribution of Normalized Errors for {NUM_ELECTRODES} Electrodes (5 - 6.5 cm)')
plt.xlabel('Normalized Error (%)')
plt.ylabel('Frequency')
plt.grid(True)
plt.savefig(f"result_plots/{NUM_ELECTRODES}/distributions_normalized_errors_5_to_6_5.png", bbox_inches='tight', dpi=300)
plt.close()
