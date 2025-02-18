import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report
from pytorch_lightning.callbacks import ModelCheckpoint
from dgl.nn.pytorch import GATConv, GraphConv, ChebConv

from get_dataset import DatasetCSD
from modules.utils import stack_batch_graph, get_loaders
from modules.nets.swaroop_sep_nets import end2end_single_task_v2

from modules.nets.swaroop_sep_nets import *

# === Configurations ===
ROOT_PATH = "/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/checkpoints/speed_est/quad/test/"
MODEL_PATH = f"{ROOT_PATH}best-checkpoint.ckpt"
NUM_ELECTRODES = 20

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

# === Utility Functions ===
def bucketize(labels: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Assign each label to the nearest bin index."""
    return torch.tensor([torch.argmin(torch.abs(bins - label)).item() for label in labels], dtype=torch.long)

def compute_normalized_error(true_speeds: torch.Tensor, predicted_speeds: torch.Tensor):
    """Compute mean normalized error and standard error."""
    normalized_errors = (true_speeds - predicted_speeds) / true_speeds * 100
    return normalized_errors.mean().item(), normalized_errors.std().item() / (len(normalized_errors) ** 0.5), normalized_errors

def compute_rmse(true_speeds: torch.Tensor, predicted_speeds: torch.Tensor) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    return ((true_speeds - predicted_speeds) ** 2).mean().sqrt().item()

def assign_to_bins(speeds, bins):
    """Find the closest bin for each speed."""
    return torch.tensor([torch.argmin(torch.abs(bins - speed)).item() for speed in speeds], dtype=torch.long)

# === Model Initialization ===
def initialize_model():
    """Load datasets, initialize model, and setup dataloaders."""

    # === Graph Construction Parameters ===
    g_params = {
        "type": "knn",       # Graph type: k-nearest neighbors
        "n_neighb": 3,       # Number of neighbors
        "normalize": None,    # No normalization
        "threshold": 30,      # Distance threshold
        "self_loop": True,    # Add self-loops
        "hessian_param": None # No Hessian parameterization
    }

    # === Load Datasets ===
    episodes = list(range(-1))  # Default episode range
    train_dataset = load_dataset(f"train_{NUM_ELECTRODES}", episodes, g_params)
    val_dataset = load_dataset(f"val_{NUM_ELECTRODES}", episodes, g_params)
    test_dataset = load_dataset(f"test_{NUM_ELECTRODES}", episodes, g_params)

    # === Standardization & Graph Initialization ===
    train_dataset.transform_dataset(test_dataset, val_dataset)  # Normalize datasets
    DGL_g = train_dataset.get_dgl_graph()  # Create DGL graph from training data
    
    datasets = [train_dataset, test_dataset, val_dataset]

    # === Define Model Hyperparameters ===
    args = argparse.Namespace(
        task=3,                # Task type: Speed estimation
        test_only=False,        # Whether to run only on test data
        EEG_elec=NUM_ELECTRODES,            # Number of EEG electrodes
        dataset_dir_name=f'train_{NUM_ELECTRODES}',
        test_dataset=f'test_{NUM_ELECTRODES}',
        num_electrodes=NUM_ELECTRODES,      # Same as EEG_elec (redundant but explicit)
        overlap_window=False,   # Whether to use overlapping time windows
        step_feat=290,          # Feature step size
        batch_size=50,          # Batch size
        heads=18,               # Number of attention heads (for GAT)
        nhid=64,                # Hidden layer size
        stgat_blocks=4,         # Number of STGAT layers
        timeblock_layer=4,      # Number of time convolution layers
        dropout=0.3,            # Dropout rate
        temporal_label_only=True,   # Whether only to store temporal label
        learning_rate=0.00025,
        weight_decay=0.0005,
        mlp_layers=2,
        support_size=100,
        readout_type='GlobalAttention'  # Pooling method for graph embeddings
    )
    
    # === Create Data Loaders ===
    train_loader, test_loader, val_loader = get_loaders(args, datasets)

    # === Print Dataset Sizes ===
    print(f"Train: {len(train_loader)}, Test: {len(test_loader)}, Val: {len(val_loader)}")

    return train_loader, test_loader, val_loader, DGL_g, args


# === Model Loading & Checkpoint Management ===
def load_trained_model(model_path, g, test_loader):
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

# === Evaluation & Visualization ===
def evaluate_model(test_loader, model):
    """Evaluate the model and generate performance metrics, including classification accuracy, error analysis, 
    and unique speed identification. Also visualizes results."""

    # === Step 1: Collect Predictions and Labels ===
    test_data, labels = [], []
    model = model.to('cuda')  # Move model to GPU

    for i, batch in enumerate(test_loader):
        inputs, true_labels = batch[0], batch[1]
        labels.append(true_labels.squeeze().tolist())  # Extract ground truth labels
        test_data.append(inputs.squeeze())  # Extract input features
        
        if i == 99:  # Limit to 100 batches for performance reasons
            break

    # Convert labels to tensor
    labels_data = torch.tensor(labels)

    # Define speed bins for classification
    speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)], device='cpu')  # Move to CPU

    # === Manual Testing (Generate Predictions) ===
    preds = []
    for batch in test_data:
        batch_cuda = batch.to('cuda')  # Move batch to GPU
        
        with torch.no_grad():  # Disable gradient computation
            output = model(batch_cuda)  # Get model predictions
            preds.append(output.cpu())  # Store predictions on CPU
        
        # Free up GPU memory
        del batch_cuda
        torch.cuda.empty_cache()

    # Convert predictions to tensor
    preds_fin = torch.FloatTensor(torch.stack(preds))  # Stack predictions into a tensor

    # === Step 2: Compute Model Predictions ===
    pred_classes = torch.argmax(preds_fin, dim=2)  # Get class predictions (highest probability index)
    predicted_speeds = speed_bins[pred_classes]  # Map predicted classes to speed values

    # === Step 3: Compute Performance Metrics ===
    mean_error, se, normalized_errors = compute_normalized_error(
        labels_data.reshape(-1).cpu(), predicted_speeds.reshape(-1).cpu()
    )

    print(f"Mean Normalized Error: {mean_error:.2f}%")
    print(f"Standard Error: {se:.2f}%")

    # === Step 4: Classification Accuracy ===
    labels_classes = bucketize(labels_data.reshape(-1), speed_bins)  # Convert labels to class indices
    preds_classes = pred_classes.reshape(-1)  # Flatten predictions

    accuracy = (preds_classes == labels_classes).float().mean().item()
    print(f"Accuracy: {accuracy:.2f}")

    # Generate a classification report for detailed evaluation
    report = classification_report(
        labels_classes, preds_classes, 
        target_names=[f"Speed {speed:.2f}" for speed in speed_bins],
        zero_division=1, labels=list(range(len(speed_bins)))
    )
    
    print(report)

    # === Step 5: Identify Unique Speeds in the Dataset ===
    unique_speeds = sorted(set(labels_data.reshape(-1).tolist()))
    print("Unique Speeds:", unique_speeds)

    # === Step 6: Visualize Results ===
    visualize_results(labels_data, predicted_speeds)

def visualize_results(labels_data: torch.Tensor, predicted_speeds: torch.Tensor):
    """Visualize model performance through three key plots:
    1. Ground Truth Speed Distribution
    2. True vs Predicted Speed for a Random Sample
    3. Residual Plot for a Random Batch
    """

    # === Plot 1: Ground Truth Speed Distribution ===
    plt.figure(figsize=(20, 4))
    plt.plot(labels_data.reshape(-1), label='Ground Truth', color='blue')
    plt.legend()
    plt.title('Ground Truth Speed')
    plt.xlabel('Sample Index')
    plt.ylabel('Speed (mm/min)')
    plt.grid(True)
    plt.show()
    
    # === Plot 2: True vs Predicted Speed for a Random Sample ===
    index = np.random.randint(0, len(labels_data))
    
    plt.figure(figsize=(20, 5))
    plt.plot(predicted_speeds[index].cpu(), label='Predicted', marker='o', color='r')
    plt.plot(labels_data[index], label='True', marker='x', color='b')
    plt.xlabel("Batch Index")
    plt.ylabel("Speed (mm/min)")
    plt.title(f'True vs Predicted Speed for Sample {index}')
    plt.legend()
    plt.grid(True)
    plt.show()

    # === Plot 3: Residual Plot (Error Analysis) for a Random Batch ===
    batch_idx = np.random.randint(0, len(labels_data))
    residuals = labels_data[batch_idx] - predicted_speeds[batch_idx].cpu()

    plt.figure(figsize=(20, 5))
    plt.plot(residuals, marker='o', color='black', label='Residuals')
    plt.axhline(y=residuals.mean(), color='r', linestyle='--', label='Mean Residual')
    plt.xlabel("Batch Index")
    plt.ylabel("Residual (mm/min)")
    plt.title(f"Residual Plot for Batch {batch_idx} (Mean Residual: {residuals.mean():.2f})")
    plt.legend()
    plt.grid(True)
    plt.show()

# === Main Execution ===
if __name__ == "__main__":
    train_loader, test_loader, val_loader, DGL_g, args = initialize_model()
    model = load_trained_model(MODEL_PATH, DGL_g, test_loader)
    
    evaluate_model(test_loader, model)
