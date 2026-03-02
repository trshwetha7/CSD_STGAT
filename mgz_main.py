# mgz_main.py
import os
import argparse
import sys
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
plt.ion() # Make plots appear immediately
import seaborn as sns
from sklearn.metrics import *
from pytorch_lightning.callbacks import ModelCheckpoint
from dgl.nn.pytorch import GATConv, GraphConv, ChebConv

from checkpoints.get_dataset import DatasetCSD
from modules.utils import stack_batch_graph, get_loaders
from modules.nets.swaroop_sep_nets import end2end_single_task_v2

from modules.nets.swaroop_sep_nets import *

# === Configurations ===
ROOT_PATH = "/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/checkpoints/speed_est/quad/test/"
MODEL_PATH = "/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/checkpoints/speed_est/unshuffled/win290x50_25newbins/epoch_val_loss=0.000.ckpt"
NUM_ELECTRODES = 20

# === Define Model Hyperparameters ===
args = argparse.Namespace(
    task=3,                
    test_only=False,        
    EEG_elec=NUM_ELECTRODES,            
    dataset_dir_name=f'train_{NUM_ELECTRODES}',
    test_dataset=f'test_{NUM_ELECTRODES}',
    num_electrodes=NUM_ELECTRODES,      
    overlap_window=True,
    step_feat=290,          
    epochs=76,
    batch_size=32,  # Decrease batch size to stabilize training
    heads=12,  # Reduce number of attention heads (more stable training)
    nhid=128,  # Increase hidden layer size
    stgat_blocks=5,  # Reduce STGAT layers
    timeblock_layer=4,  # Reduce time convolution layers
    dropout=0.0,  # Reduce dropout
    temporal_label_only=False,  
    learning_rate=0.0001,  # Slightly increase learning rate
    weight_decay=0.0001,  # Reduce weight decay to allow better learning
    mlp_layers=3,
    support_size=100,
    decay_patience=5,
    readout_type='GlobalAttention'
)

# === Set Random Seed (for Reproducibility) ===
def set_random_seed(seed=42):
    """Set random seed for reproducibility."""
    random.seed(seed)               # Python random module
    np.random.seed(seed)            # NumPy
    torch.manual_seed(seed)         # PyTorch CPU
    torch.cuda.manual_seed(seed)    # PyTorch GPU (Single GPU)
    torch.cuda.manual_seed_all(seed) # PyTorch Multi-GPU
    torch.backends.cudnn.deterministic = True  # Ensure deterministic behavior for CuDNN
    torch.backends.cudnn.benchmark = False  # Disable CuDNN auto-tuning for deterministic results

# === Dataset Loading ===
def load_dataset(dataset_type: str, episodes: list, gparams: dict) -> DatasetCSD:
    """Load dataset based on provided parameters."""
    dataset_params = {
        "dataset_dir": dataset_type,
        "subsampling": 3,
        "preprocess_each_episode": False,
    }

    return DatasetCSD(
        episode_lst=episodes,
        dataset_params=dataset_params,
        invalid_tail=80,
        transform="normal",
        g_params=gparams,
        condense=False,
    )

def initialize_data_loaders():
    # Initialize params
    g_params = {
          'type': 'knn',
          'n_neighb': 3,
          'normalize': None,
          'threshold': 30,
          'self_loop': True,
          'hessian_param': None     
      }
    episodes = list(range(-1))
    
    # Load datasets
    train_dataset = load_dataset(f'train_{NUM_ELECTRODES}', episodes, g_params)
    val_dataset = load_dataset(f'val_{NUM_ELECTRODES}', episodes, g_params)
    test_dataset = load_dataset(f'test_{NUM_ELECTRODES}', episodes, g_params)
    
    # Standardize data
    train_dataset.transform_dataset(test_dataset, val_dataset) 
    DGL_g = train_dataset.get_dgl_graph()
    
    datasets = [train_dataset, test_dataset, val_dataset]
    
    train_loader, test_loader, val_loader = get_loaders(args, datasets)
    print('lengths of train, val, test:', len(train_loader), len(val_loader), len(test_loader))
    
    return train_loader, test_loader, val_loader, DGL_g

# === Model Loading & Checkpoint Management ===
def load_trained_model(g, test_loader):
    """Load a trained model from a checkpoint file."""

    # === Checkpoint Settings ===
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',  # Track validation loss for best model selection
        dirpath=ROOT_PATH,  # Directory to store checkpoints
        filename='best-checkpoint',  # Name for the saved model file
        save_top_k=1,  # Save only the best model
        mode='min',  # Minimize validation loss (best performance)
        save_last=True # Always save the last checkpoint
    )

    # === Initialize PyTorch Lightning Trainer ===
    trainer = pl.Trainer(
        callbacks=[checkpoint_callback],  
        logger=False,  # Disable logging
        gpus=1,  # Use a single GPU
        num_nodes=1,  # Single-node training
        strategy='ddp'  # Distributed Data Parallel (DDP) strategy
    )

    # === Load Pretrained Model OR Initialize New Model===
    # If checkpoint exists, load it; otherwise, initialize a new model
    if os.path.exists(MODEL_PATH):
        print(f"Loading checkpoint from {MODEL_PATH}...")
        model = end2end_single_task_v2.load_from_checkpoint(MODEL_PATH, g=g, test_loader=test_loader)
    else:
        print("No checkpoint found. Initializing new model...")
        model = end2end_single_task_v2(g=g, args=args)
    return model


def compute_normalized_error_iterative(true_speeds, predicted_speeds):
    errors = []
    
    # Iterate over batches
    for i in range(len(true_speeds)):
        # Extract batch predictions and ground truth
        pred_batch = predicted_speeds[i].to('cuda')
        true_batch = true_speeds[i].to('cuda')
        
        print(f"Batch {i+1}:")
        print(f"Predicted Speeds Shape: {pred_batch.shape}, True Speeds Shape: {true_batch.shape}")
        print("Predicted Speeds:\n", pred_batch)
        print("True Speeds:\n", true_batch)
        
        # Compute normalized error for the batch
        normalized_error = ((true_batch - pred_batch) / true_batch) * 100
        print("Normalized Error for Batch:\n", normalized_error)
        
        # Compute the mean normalized error for the batch
        batch_mean_error = normalized_error.mean().item()
        print(f"Batch Mean Normalized Error: {batch_mean_error:.2f}%")
        
        # Append normalized errors for all elements in the batch
        errors.extend(normalized_error.tolist())
        print("-" * 30)
        # clear memory
        del pred_batch, true_batch, normalized_error
        torch.cuda.empty_cache()

    # Convert errors list to a tensor
    errors_tensor = torch.tensor(errors)
    
    # Calculate aggregate metrics
    overall_mean_error = errors_tensor.mean().item()
    print(errors_tensor.shape)
    overall_std_error = errors_tensor.std().item()
    overall_se = overall_std_error / (len(errors_tensor) ** 0.5)
    
    print(f"Overall Mean Normalized Error: {overall_mean_error:.2f}%")
    print(f"Overall Standard Error: {overall_se:.2f}%")
    
    return overall_mean_error, overall_se, errors_tensor

def compute_normalized_error(true_speeds, predicted_speeds):
    normalized_errors = (true_speeds - predicted_speeds) / true_speeds * 100
    mean_error = normalized_errors.mean().item()
    std = normalized_errors.std().item()
    se = std / (len(normalized_errors) ** 0.5)
    return mean_error, se, normalized_errors

# average rmse error
def compute_rmse(true_speeds, predicted_speeds):
    rmse = ((true_speeds - predicted_speeds) ** 2).mean().sqrt().item()
    return rmse

def assign_to_bins(speeds, bins):
    bin_indices = []
    for speed in speeds:
        # Find the index of the closest bin
        diff = torch.abs(bins - speed)
        closest_bin_idx = torch.argmin(diff).item()
        bin_indices.append(closest_bin_idx)
    return torch.tensor(bin_indices, dtype=torch.long)

def bucketize(labels, bins):
    indices = []
    for label in labels:
        diff = torch.abs(bins - label)
        idx = torch.argmin(diff).item()
        indices.append(idx)
    
    return torch.tensor(indices, dtype=torch.long)

# === Plot and Save Function ===
def show_and_save_plot(save_path):
    """Show plot if possible, otherwise save it."""
    if "DISPLAY" in os.environ:
        plt.show(block=True)  # Ensures blocking display
    else:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.close()

if __name__ == "__main__":
    # === 0. Set random seed for reproducibility ===
    set_random_seed(seed=42)
    
    # === 1. Initialize data ====
    train_loader, test_loader, val_loader, DGL_g = initialize_data_loaders()
    
    # === 2. Initialize model ===
    model = load_trained_model(DGL_g, test_loader)
    
    test_data = []
    labels = []
    for i, batch in enumerate(test_loader):
        
        # Last batch - break
        if len(batch[0]) < args.batch_size:
            break
        
        labels.append(batch[1].squeeze().tolist())
        test_data.append(batch[0].squeeze().tolist())

    test_data = torch.tensor(test_data)
    print('Test data', test_data.shape)
    labels_data = torch.tensor(labels)
    print('Labels data', labels_data.shape)
    
    # Plot ground truth speed
    plt.figure(figsize=(20, 4))
    plt.plot(labels_data.reshape(-1), label='true')
    plt.legend()
    plt.title('Ground truth Speed')
    plt.xlabel('batch_size * num_batches')
    plt.ylabel('speed (mm/min)')
    
    # Manual Testing
    model = model.to('cuda')
    preds = []
    for batch in test_data:
        batch_cuda = batch.to('cuda')
        
        with torch.no_grad():
            output = model(batch_cuda)
            preds.append(output.cpu())

        del batch_cuda
        torch.cuda.empty_cache()
    
    preds_fin = torch.FloatTensor(torch.stack(preds))
    print('preds_fin.shape:', preds_fin.shape)
    pred_classes = torch.argmax(preds_fin, dim=2)
    print('pred_classes[0]:', pred_classes[0])
    speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)], device='cuda')
    predicted_speeds = speed_bins[pred_classes]
    print('predicted_speeds[0]:', predicted_speeds[0])
    
    # Plot GT vs Prediction for one sample
    i = np.random.randint(0, len(labels_data))
    plt.figure(figsize=(20, 5))
    plt.plot(predicted_speeds[i].cpu(), label='Pred', marker='o', color='r')
    plt.plot(labels_data[i], label='True', marker='x', color='b')
    plt.xlabel("Batch Index")
    plt.ylabel("Speed Label (mm/min)")
    plt.title('True vs Pred for sample {}'.format(i))
    plt.legend()
    
    # Compute normalized errors
    mean_error, se, normalized_errors = compute_normalized_error_iterative(labels_data, predicted_speeds)

    # Visualize the normalized errors
    plt.figure(figsize=(10, 5))
    plt.hist(normalized_errors.numpy(), bins=20, color='blue', alpha=0.7, edgecolor='black')
    plt.title('Distribution of Normalized Errors (Iterative)')
    plt.xlabel('Normalized Error (%)')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.show()
    
    print('normalized_errors:', len(normalized_errors))
    
    # residual plot
    batch_idx = np.random.randint(0, len(labels_data))
    plt.figure(figsize=(20, 5))

    # Compute residuals
    residuals = labels_data[batch_idx] - predicted_speeds[batch_idx].cpu()
    plt.plot(residuals, marker='o', color='black')
    plt.xlabel("Batch Index")
    plt.ylabel("Residual (mm/min)")

    # add the average residual to the title
    plt.title(f"Residual Plot for Batch {batch_idx} (Mean Residual: {residuals.mean():.2f})")

    # add line of the mean residual
    plt.axhline(y=residuals.mean(), color='r', linestyle='--', label='Mean Residual')

    # Compute Normalized Errors
    true_speeds = labels_data.reshape(-1).cpu()
    predicted_speeds_flat = predicted_speeds.reshape(-1).cpu()

    mean_error, se, normalized_errors = compute_normalized_error(true_speeds, predicted_speeds_flat)

    print(f"Mean Normalized Error: {mean_error:.2f}%")
    print(f"Standard Error: {se:.2f}%")
    
    
    
    # Plot GT vs Predictions for overall speed classification
    labels_reshaped = labels_data.reshape(-1).cpu()
    preds_reshaped = predicted_speeds.reshape(-1).cpu()

    index = 400
    plus = 200

    plt.figure(figsize=(20, 6))
    plt.plot(labels_reshaped[index:index+plus], label='Groundtruth', color='blue')
    plt.plot(preds_reshaped[index:index+plus], label='Predictions', color='red', linestyle='--')
    plt.title('Groundtruth vs Predictions for CSD Speed Classification')
    plt.xlabel('Sample Index')
    plt.ylabel('Speed (mm/min)')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    print(f"RMSE: {compute_rmse(true_speeds, predicted_speeds_flat):.2f}")
    
    ground_truth_speeds = torch.tensor([0.996114743821154, 1.4585965891666899, 1.944795452222253, 
                                    2.402394382156901, 2.9171931783333798, 3.4033920413889427, 
                                    3.7127913178788465, 4.084070449666731, 4.537856055185257, 
                                    5.105088062083414, 5.8343863566667595, 6.806784082777885], 
                                   dtype=torch.float32)

    speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)], dtype=torch.float32)
    
    ground_truth_classes = assign_to_bins(ground_truth_speeds, speed_bins)
    
    print('speed_bins:', speed_bins)
    print('labels_data[0]:', labels_data[0])
    print('bucketized:', bucketize(labels_data[0], speed_bins))
    print('pred_classes[0]:', pred_classes[0])
    
    labels_flat = labels_data.reshape(-1)
    labels_classes = bucketize(labels_flat, speed_bins)
    preds_classes = pred_classes.reshape(-1)
    
    accuracy = (preds_classes == labels_classes).float().mean().item()
    print(f"Accuracy: {accuracy:.2f}")
    
    report = classification_report(labels_classes, preds_classes, 
                               target_names=[f"Speed {speed:.2f}" for speed in speed_bins],
                               zero_division=1, labels=list(range(len(speed_bins))))

    print(report)
    
    # Plot confusion matrix
    conf_matrix = confusion_matrix(labels_classes, preds_classes)
    conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(12, 10))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()
    
    # loop through labels_data[i] and find the unique speeds
    unique_speeds = set()
    for batch in labels_data:
        arr = batch.tolist()
        unique_speeds.update(arr)

    unique_speeds = sorted(list(unique_speeds))
    print('unique_speeds:', unique_speeds)
    

        
    

        
    
    