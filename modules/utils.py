import dgl
import scipy
import numpy as np
import torch
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import Callback
from mat73 import loadmat as loadmat73


def stack_batch_graph(x, adj):
    if isinstance(adj, np.ndarray):
        N = adj.shape[0]
    else:
        N = adj.number_of_nodes()

    assert x.shape[0] % N == 0

    num_graphs = x.shape[0] // N
    graph_lst = [adj] * num_graphs

    if isinstance(adj, np.ndarray):
        batched_adj = scipy.linalg.block_diag(*graph_lst)
    else:
        batched_adj = dgl.batch(graph_lst)

    return batched_adj


def print_progress_bar(
        iteration,
        total,
        prefix='',
        suffix='',
        decimals=1,
        length=100,
        fill='█',
        print_end="\r"):
    """
    Call in a loop to create terminal progress bar
    Got from https://stackoverflow.com/questions/3173320/text-progress-bar-in-the-console
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 *
                                                     (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    print('\r%s |%s| %s%% %s' % (prefix, bar, percent, suffix), end=print_end)
    # Print New Line on Complete
    if iteration == total:
        print()


def load_sensor_loc(args):
    if args.custom_sensor_loc is None:
        if args.patient == -1:
            temp_x = np.zeros((args.EEG_elec, 1))
            temp_y = np.zeros((args.EEG_elec, 1))
            patient_list = [1, 2, 4]
            for patient_id in patient_list:
                temp = loadmat73('./Data/matlab_data_generation/sensor_locs_alphax_alphay_{}_{}.mat'.format(patient_id, args.EEG_elec))
                temp_x += np.expand_dims(temp['Alpha_x'], 1)
                temp_y += np.expand_dims(temp['Alpha_y'], 1)
            temp_x = temp_x / len(patient_list)
            temp_y = temp_y / len(patient_list)
        else:
            temp = loadmat73('./Data/matlab_data_generation/sensor_locs_alphax_alphay_{}_{}.mat'.format(args.patient, args.EEG_elec))
            temp_x = np.expand_dims(temp['Alpha_x'], 1)
            temp_y = np.expand_dims(temp['Alpha_y'], 1)
        res = torch.tensor(np.concatenate([temp_x, temp_y], axis=1))
    else:
        temp = loadmat73(args.custom_sensor_loc)
        temp_x = np.expand_dims(temp['Alpha_x'], 1)
        temp_y = np.expand_dims(temp['Alpha_y'], 1)
        res = torch.tensor(np.concatenate([temp_x, temp_y], axis=1))
    res = res.float()
    return res


def get_support(args):
    if args.task == 2:
        support = load_sensor_loc(args)
    else:
        if args.task == 3:
            start = 0.0
            end = 7.0
        else:
            start = 0.0
            end = 9.0
        support = torch.linspace(start=start,
                                 end=end,
                                 steps=args.support_size).unsqueeze(0)
    return support


def get_loaders(args, datasets):
    train_dataset = datasets[0]
    loaders = []
    for dataset_id in range(len(datasets)):
        dataset = datasets[dataset_id]
        if dataset is not None:
            datasets[dataset_id] = dataset.modify_pred_dataset(args)
            loaders.append(DataLoader(dataset,
                                      num_workers=1,
                                      batch_size=args.batch_size,
                                      shuffle=(dataset_id == 0),
                                      pin_memory=True))
        else:
            loaders.append(None)
    return loaders[0], loaders[1], loaders[2]
