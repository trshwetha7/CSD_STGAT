import dgl
import scipy
import numpy as np
import torch
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import Callback
from mat73 import loadmat as loadmat73
from scipy.io import loadmat

def secure_loadmat(path):
    try:
        f = loadmat(path)
    except NotImplementedError:
        f = loadmat73(path)
    return f

def stack_batch_graph(x, adj):
    """ 
    Function to batching graph.

    Arguments:
        x: The data. must be a numpy or pytorch tensor/array/matrix
        adj: The graph. Could be a tensor adjacency matrix or dgl graph
    Returns:
        batched_adj: The batched graph. Same type as adj
    """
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
    """ 
    Function to load sensor_loc files. Which file to load will depend on
    the EEG_elec, patient variable in args. When patient is set to -1, will
    load patient 1,2 and 4's headmodel and average them. The base directory 
    is stored in base_path variable.
    Alternatively, if the custom_sensor_loc flag is not None, then will load the file 
    specified by that string variable.

    Arguments: 
        args: The argument object that contains the namespace of input args
    Returns:
        res: A [num_elec, 2] torch tensor that contains the alpha x, y location
            of electrodes.
    """
    base_path = 'Data/matlab_data_generation/' # Change this to the path of the sensor_loc files
    if args.custom_sensor_loc is None:
        if args.patient == -1:
            temp_x = np.zeros((args.EEG_elec, 1))
            temp_y = np.zeros((args.EEG_elec, 1))
            patient_list = [1, 2, 4]
            for patient_id in patient_list:
                temp = secure_loadmat(base_path+'sensor_locs_alphax_alphay_{}_{}.mat'.format(patient_id, args.EEG_elec))
                temp_x += np.expand_dims(temp['Alpha_x'], 1)
                temp_y += np.expand_dims(temp['Alpha_y'], 1)
            temp_x = temp_x / len(patient_list)
            temp_y = temp_y / len(patient_list)
        else:
            temp = secure_loadmat(base_path+'sensor_locs_alphax_alphay_{}_{}.mat'.format(args.patient, args.EEG_elec))
            temp_x = np.expand_dims(temp['Alpha_x'], 1)
            temp_y = np.expand_dims(temp['Alpha_y'], 1)
        res = torch.tensor(np.concatenate([temp_x, temp_y], axis=1))
    else:
        temp = secure_loadmat(args.custom_sensor_loc)
        temp_x = np.expand_dims(temp['Alpha_x'], 1)
        temp_y = np.expand_dims(temp['Alpha_y'], 1)
        res = torch.tensor(np.concatenate([temp_x, temp_y], axis=1))
    res = res.float()
    return res


def get_support(args):
    """
    The function that creates the support for estimation of speed and width.
    The support for both tasks are calculated from a linear discretization of
    an interval. How many chunks to split into is specified by the variable support_size.

    Arguments:
        args: The argument object that contains the namespace of input args.
    Returns:
        support: The support calculated. A tensor of size [support_size, ]
    """
    if args.task == 2:
        support = load_sensor_loc(args)
    else:
        if args.task == 3:  # speed
            start = 0.0
            end = 7.0
        else:               # width
            start = 0.0
            end = 6.5 
        support = torch.linspace(start=start,
                                 end=end,
                                 steps=args.support_size).unsqueeze(0)
    return support

def get_loaders(args, datasets):
    """
    It takes the dataset objects and creates dataloaders, before 
    doing some preprocessings. Only the training dataset is shuffled.

    Arguments:
        args: The argument object that contains the namespace of input args
        datasets: A list or tuple of available datasets. The first is assumed to be the training set. 
                  length <= 3
    Returns:
        loaders 1,2,3: The loaders in corresponding order of input.
    """
    loaders = []
    for dataset_id in range(len(datasets)):
        dataset = datasets[dataset_id]
        if dataset is not None:   
            
            if 1979 in dataset.file_dict.keys():
                print('D[1979]:', len(dataset.file_dict[1979])) # Prints 5
                     
            dataset_processed = dataset.modify_pred_dataset(args, in_place=False)
            shuffle = True
            print(f"Shuffle {dataset_id} for is: ", shuffle)
            
            if 1979 in dataset_processed.file_dict.keys():
                print('D[1979]:', len(dataset_processed.file_dict[1979][1])) # Should print 2 (?), but prints 1
                
            loaders.append(DataLoader(dataset_processed,
                                    num_workers=1,
                                    batch_size=args.batch_size, 
                                    # finish in one go if not train
                                    shuffle=shuffle, # dataset_id == 0 and args.task <= 1,
                                    pin_memory=True,
                                    drop_last=True))
        else:
            # When a dataset is not given, just return a None
            loaders.append(None)
    return loaders[0], loaders[1], loaders[2]

def standard_error_kappa(conf_mtx):
    # https://ncss-wpengine.netdna-ssl.com/wp-content/themes/ncss/pdf/Procedures/PASS/Confidence_Intervals_for_Kappa.pdf
    N = np.sum(conf_mtx)
    conf_mtx = conf_mtx / N

    P_1 = np.sum(conf_mtx, axis=1)[0]
    P1_ = np.sum(conf_mtx, axis=0)[0]
    P11 = conf_mtx[0,0]
    P12 = conf_mtx[0,1]
    P_2 = np.sum(conf_mtx, axis=1)[1]
    P2_ = np.sum(conf_mtx, axis=1)[1]
    P22 = conf_mtx[1,1]
    P21 = conf_mtx[1,0]
    PO = np.sum(np.diagonal(conf_mtx))
    PE = P_1 * P1_ + P_2 * P2_

    temp = PO * (1-PE)**2
    temp -= (PO * PE - 2*PE + PO)**2
    temp += 2 * (1-PO) * (1-PE) * ((P11 * (P_1 + P1_))**2 + (P22 * (P_2 + P2_))**2)
    temp += (1-PO)**2*( P12 * (P_1 + P2_)**2 + P21 * (P_2 + P1_)**2 )
    return np.sqrt(temp)/(1-PE)**2/np.sqrt(N)