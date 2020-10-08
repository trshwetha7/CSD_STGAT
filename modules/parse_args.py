import argparse
import torch
import numpy as np
import random
from get_dataset import DatasetCSD
import pytorch_lightning as pl
from pytorch_lightning import seed_everything

def parse_main():
    parser = argparse.ArgumentParser()

    """
    General setup of problem
    """
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--fast_dev_run', action='store_true')
    parser.add_argument('--EEG_elec', type=int, default=-1)
    parser.add_argument('--patient', type=int, default=-1)
    parser.add_argument('--custom_sensor_loc', type=str, default=None)
    parser.add_argument('--seed', type=int, default=555)
    # The random see to use, for reproducibility
    parser.add_argument('--log_path', type=str, default='runs/default_log')
    # The path to store the tensorboardx log.
    parser.add_argument('--checkpoint_path', type=str, default='checkpoints/defualt_checkpoint')
    parser.add_argument('--net', type=str, default='pna')
    # The graph network to use after feature extraction.
    # Could be one of: gcn, gat, MLP (Does not use graph).
    parser.add_argument('--step_feat', type=int, default=70)
    # The number of time steps to include as input
    parser.add_argument('--step_ahead', type=int, default=15)
    # The number of time steps to look ahead when generating the prediction ground truth.
    parser.add_argument('--task', type=int, default=0)
    # The task to perform, 0-5.
    # 0: Classification; 1: prediction; 2: X origin estimate; 3: Y origin estimate;
    # 4: Speed estimate; 5: Width estimate.
    parser.add_argument('--test_only', action='store_true')
    # If specified, will only load the checkpoints and test (and val if available).
    parser.add_argument('--original_density', type=int, default=-1)
    # When sharing models between densities, use this to indicate original densities

    """
    General hyper-parameters
    """
    parser.add_argument('--learning_rate', type=float, default=0.00025)
    parser.add_argument('--batch_size', type=int, default=50)
    # Duh
    parser.add_argument('--auto_find_batch_size', action='store_true')
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--decay_patience', type=int, default=5)
    parser.add_argument('--loss_type', type=str, default='mse_nll')
    parser.add_argument('--alpha', type=float, default=0.999)
    # Constant for loss type to tweak
    parser.add_argument('--subsampling', type=int, default=3)
    # The ratio to subsample the raw data when preprocessing.
    parser.add_argument('--overlap_window', action='store_true')
    # Whether windows will be overlapping when creating data from raw data.
    parser.add_argument('--support_size', type=int, default=80)
    # Specify the size of the support for aby estimation task
    parser.add_argument('--gamma', type=float, default=0.1)

    """
    Dataset generation specifics
    """
    parser.add_argument('--dataset_dir_name', type=str, default='full_training_dataset_EEG_elec_20_Subject_124')
    # The name of the directory that contains the training data in Data/ready_data/.
    # Even if you are not training, still need to include since need to use training
    # data statistics to transform test or val set.
    parser.add_argument('--test_dataset', type=str, default=None)
    # Directory for test dataset. Similar to training set.
    parser.add_argument('--val_dataset', type=str, default=None)
    # If it's not None, will do cross validation.
    parser.add_argument('--dataset_size', type=int, default=-1)
    # The number of epochs to include in training set. Leave at -1 to load all.
    parser.add_argument('--no_weight_balancing', action='store_false')
    # If specified, will not use weight balancing for classification and prediction.

    """
    Graph formation parameters
    """
    parser.add_argument('--graph_type', type=str, default='knn')
    # One of knn or thresholded_gaussian
    parser.add_argument('--g_threshold', type=float, default=30)
    parser.add_argument('--normalize', type=str, default=None)
    parser.add_argument('--hessian_param', type=float, default=None)
    parser.add_argument('--no_self_loop', action='store_true')
    parser.add_argument('--n_neighb', type=int, default=3)

    """
    ResNet hyperparameters
    """
    parser.add_argument('--resnet_type', type=str, default='34')

    """
    Network structure hyperparameters
    """
    parser.add_argument('--extractor_type', type=str, default='resnet')
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--hiddens', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--readout_type', type=str, default='GlobalAttention')

    """
    Pre-processing options
    """
    parser.add_argument('--transform', type=str, default='normal,standard')

    args = parser.parse_args()
    invalid_tail = 80

    """
    Reproducibility
    """
    seed_everything(args.seed)

    """
    Load and preprocess dataset
    """
    episodes = list(range(args.dataset_size))

    g_params = {
        'type': args.graph_type,
        'n_neighb': args.n_neighb,
        'normalize': args.normalize,
        'threshold': args.g_threshold,
        'self_loop': not args.no_self_loop,
        'hessian_param': args.hessian_param
    }

    dataset_params = {
        'dataset_dir': args.dataset_dir_name,
        'subsampling': args.subsampling
    }

    # If test only, also comes in this branch.
    train_dataset = DatasetCSD(episode_lst=episodes,
                        dataset_params=dataset_params,
                        invalid_tail=invalid_tail,
                        transform=args.transform,
                        g_params=g_params)
    weight_balancing, DGL_g, g = train_dataset.process_arguments(args)

    if args.test_dataset is not None:
        dataset_params['dataset_dir'] = args.test_dataset
        test_dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        _, _, _ = test_dataset.process_arguments(args)
    else:
        test_dataset = None

    if args.val_dataset is not None:
        dataset_params['dataset_dir'] = args.val_dataset
        val_dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        _, _, _ = val_dataset.process_arguments(args)
    else:
        val_dataset = None

    train_dataset.transform_dataset(test_dataset, val_dataset)
    datasets = [train_dataset, test_dataset, val_dataset]

    return datasets, args, DGL_g, weight_balancing
