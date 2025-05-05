import argparse
import torch
import numpy as np
import random
import os
from checkpoints.get_dataset import DatasetCSD
import pytorch_lightning as pl
from pytorch_lightning import seed_everything



def parse_main():
    parser = argparse.ArgumentParser()

    """
    General setup of problem
    """
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--gpus', type=int, default=1)      # --gpus & --nodes refer to this: https://pytorch-lightning.readthedocs.io/en/1.4.0/advanced/multi_gpu.html
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--fast_dev_run', action='store_true')
    parser.add_argument('--EEG_elec', type=int, default=-1)     
    parser.add_argument('--patient', type=int, default=-1)      
    parser.add_argument('--custom_sensor_loc', type=str, default=None)
    parser.add_argument('--seed', type=int, default=555)
    # The random see to use, for reproducibility
    parser.add_argument('--log_path', type=str, default='runs/default_log')
    # The path to store the tensorboardx log.
    parser.add_argument('--checkpoint_path_save', type=str, default='checkpoints/defualt_checkpoint')
    # The path to load checkpoint from
    parser.add_argument('--checkpoint_path_load', type=str, default='checkpoints/defualt_checkpoint')
    # The path to save checkpoint to
    parser.add_argument('--net', type=str, default='gat')  # not used
    # The graph network to use after feature extraction.
    # Could be one of: gcn, gat, MLP (Does not use graph).
    parser.add_argument('--step_feat', type=int, default=70)  
    # The number of time steps to include as input
    parser.add_argument('--step_ahead', type=int, default=15)  
    # The number of time steps to look ahead when generating the prediction ground truth.
    parser.add_argument('--task', type=int, default=0)      # Only difference between task 0 & 1 is how we extract the label. The label for
                                                            # prediction is taken from the future (hence the name predict). The actual number of steps into
                                                            # the future should be in the parse_arg file.
    # The task to perform, 0-5.
    # 0: Classification; 1: prediction; 2: X origin estimate & Y origin estimate;
    # 3: Speed estimate; 4: Width estimate.
    parser.add_argument('--test_only', action='store_true')
    # If specified, will only load the checkpoints and test (and val if available).
    parser.add_argument('--prediction', action='store_true')
    # If specified, will calculate the Avergae inference time one time_step input (set --batch_size 1).
    parser.add_argument('--update_avg_d', action='store_true')  # not used
    # If specified, will update the avg_d field in pna nets.
    parser.add_argument('--temporal_label_only', action='store_true')  # temporal_label refers to the fact that we hv only 1 label
                                                                       # each time step, for example task 2, as opposed to the ones where
                                                                       # multiple labels are present, for example task 0
    # If the dataset has only temporal label, specify this.
    parser.add_argument('--resume_training', action='store_true')
    parser.add_argument('--invalid_tail', type=int, default=80)     # the invalid_tail removes the end of generated sequences since the
                                                                    # convolution based pre-processing of data causes invalid outputs to be generated.
    parser.add_argument('--condensed_dataset', action='store_true')
    parser.add_argument('--weight_balancing', action='store_true')  
    parser.add_argument('--threshold_pos', type=float, default=0.5) 
    parser.add_argument('--transfer', action='store_true')     
    parser.add_argument('--preprocess_each_episode', action='store_true')

    """
    General hyper-parameters
    """
    parser.add_argument('--learning_rate', type=float, default=0.00025)
    parser.add_argument('--batch_size', type=int, default=50)
    # Minibatch GD
    parser.add_argument('--auto_find_batch_size', action='store_true')
    # Use this flag to automatically find the largest batch size possible
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    # The weight for l2 penalization of weight
    parser.add_argument('--decay_patience', type=int, default=4)
    # If validation loss stagnates for this number of epochs, will decay the lr by half
    parser.add_argument('--loss_type', type=str, default='mse_nll')
    # The loss type to use for origin estimation task
    parser.add_argument('--alpha', type=float, default=0.999)
    # Constant for loss type to tweak.
    # When loss_type == mse_nll, alpha controls the weight of nll loss.
    parser.add_argument('--subsampling', type=int, default=3)
    # The ratio to subsample the raw data when preprocessing.
    parser.add_argument('--overlap_window', default=False)
    # Whether windows will be overlapping when creating data from raw data.
    parser.add_argument('--support_size', type=int, default=100)     # resolution for the linear space for width and speed estimation task
    # Specify the size of the support for aby estimation task
    parser.add_argument('--trials', type=int, default=50)
    # The number of trials to run bayesian optimization on hyperparams

    """
    Dataset generation specifics
    """
    parser.add_argument('--dataset_dir_name', type=str, default="/Data/ready_data/")
    # The name of the directory that contains the training data in Data/ready_data/.
    # Even if you are not training, still need to include since need to use training
    # data statistics to transform test or val set.
    parser.add_argument('--test_dataset', type=str, default="/Data/ready_data/")
    # Directory for test dataset. Similar to training set.
    parser.add_argument('--val_dataset', type=str, default="/Data/ready_data/")
    # If it's not None, will do cross validation.
    parser.add_argument('--dataset_size', type=int, default=-1)
    # The number of epochs to include in training set. Leave at -1 to load all.

    """
    STGAT hyperparameters
    """

    parser.add_argument('--num_electrodes', type=int, default=256, help='number of sensors/ electrodes')
    parser.add_argument('--heads', type=int, default=18, help='number of heads in GAT layer')
    parser.add_argument('--nhid', type=int, default=64, help='Key to connecting the STGAT strucutre. out_channels of TimeBlock, spatial_channels of GATLayer, in_channels of 1st layer of 2nd TimeBlock and onwards')
    parser.add_argument('--stgat_blocks', type=int, default=5, help='number of STGAT blocks')
    parser.add_argument('--timeblock_layer', type=int, default=5, help='number of TimeBlock layer in each STGATBlock')

    parser.add_argument('--mlp_layers', type=int, default=2, help='# of MLPs in final layer')

    """
    Graph formation parameters
    # refer to g_params - argument dict for graph formation
    """
    parser.add_argument('--graph_type', type=str, default='knn')
    # One of knn or thresholded_gaussian
    parser.add_argument('--g_threshold', type=float, default=30)
    # The threshold for forming the graph when using thresholded gaussian
    parser.add_argument('--normalize', type=str, default=None)
    # what type of graph normalization to use.
    parser.add_argument('--hessian_param', type=float, default=None)
    parser.add_argument('--no_self_loop', action='store_true')
    # Specify this flag to remove the self loop. (diagonal = 0)
    parser.add_argument('--n_neighb', type=int, default=3)
    # Number of neighbors when using knn graph

    """
    ResNet hyperparameters
    """
    parser.add_argument('--resnet_type', type=str, default='18')
    # The type of resnet to use. one of 18, 34, 50, 101

    """
    Network structure hyperparameters
    """
    #parser.add_argument('--extractor_type', type=str, default='MS_resnet')  # modify from "resnet" to "MS_resnet
    # The type of extractor to use. One of MS_resnet, resnet, inception.
    #parser.add_argument('--layers', type=int, default=2)
    # The number of layers to use in the graph neural network
    #parser.add_argument('--hiddens', type=int, default=512)
    # The number of hidden units in the grpah neural network.
    parser.add_argument('--dropout', type=float, default=0.3)
    # The probability of dropout in the graph neural network and possibly MLP
    parser.add_argument('--readout_type', type=str, default='GlobalAttention')
    # The function to use to aggregate node embeddings.
    # for task 4 & 5 (width and speed estimation)
    # One of: 'GlobalAttention', 'set2set', 'min_max_mean_std'

    """
    Pre-processing options
    """
    parser.add_argument('--transform', type=str, default='normal,standard')
    # The type of pre-processing to do.
    # Any combination of normal and standard. (can be empty)

    args = parser.parse_args()
    invalid_tail = args.invalid_tail    

    """
    Reproducibility
    """
    seed_everything(args.seed)

    """
    Load and preprocess dataset
    """
    episodes = list(range(args.dataset_size))  

    # argument dict for graph formation
    g_params = {
        'type': args.graph_type,  # One of knn or thresholded_gaussian. default is knn
        'n_neighb': args.n_neighb,  # Number of neighbors when using knn graph 
        'normalize': args.normalize,  # what type of graph normalization to use.
        'threshold': args.g_threshold,  # The threshold for forming the graph when using thresholded gaussian
        'self_loop': not args.no_self_loop,  # Specify this flag to remove the self loop. (diagonal = 0)
        'hessian_param': args.hessian_param     
    }

    # argument dict for dataset formation
    dataset_params = {
        'dataset_dir': args.dataset_dir_name,   # directory that contains the training data in Data/ready_data/
        'subsampling': args.subsampling,
        'preprocess_each_episode': args.preprocess_each_episode     
    }

    if args.dataset_dir_name is not None:
        # train_dataset is an object/instance of DatasetCSD (a class)
        train_dataset = DatasetCSD(episode_lst=episodes,
                                   dataset_params=dataset_params,   # a dict
                                   invalid_tail=invalid_tail,   
                                   transform=args.transform,
                                   g_params=g_params,   # a dict
                                   condense=args.condensed_dataset)     
        DGL_g = train_dataset.get_dgl_graph()

    if args.test_dataset is not None:
        dataset_params['dataset_dir'] = args.test_dataset   # default of dataset_params['dataset_dir'] is train dataset
        test_dataset = DatasetCSD(episode_lst=episodes,
                                  dataset_params=dataset_params,
                                  invalid_tail=invalid_tail,
                                  transform=args.transform,
                                  g_params=g_params)
    else:
        test_dataset = None

    if args.val_dataset is not None:
        dataset_params['dataset_dir'] = args.val_dataset
        val_dataset = DatasetCSD(episode_lst=episodes,
                                 dataset_params=dataset_params,
                                 invalid_tail=invalid_tail,
                                 transform=args.transform,
                                 g_params=g_params)
    else:
        val_dataset = None

    if args.dataset_dir_name is not None:
        # Transform test, val dataset if available using the stat of training set
        train_dataset.transform_dataset(test_dataset, val_dataset)     
    else:   
        train_dataset = None
        assert args.test_only       # By specifying --test_only, only load the checkpoints and test (and val if available)                     
        test_dataset.transform_dataset(None, None)
        DGL_g = test_dataset.get_dgl_graph()
    datasets = [train_dataset, test_dataset, val_dataset]

    return datasets, args, DGL_g
