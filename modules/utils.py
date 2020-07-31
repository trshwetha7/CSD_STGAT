import dgl
import scipy
import numpy as np

def stack_batch_graph(x,adj):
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


def generate_CSD_dataset(gen_params):
    from oct2py import octave
    octave.addpath('./modules/data_gen.m')
    seed = gen_params['seed']
    subject = gen_params['subject']
    EEG_elec = gen_params['EEG_elec']
    speed = gen_params['speed']
    width = gen_params['width']
    eps = gen_params['eps']

    series_readings, series_labels = octave.data_gen(seed, subject, EEG_elec, speed, width, eps)
    # series_readings, series_labels of size [EEG_elec, 749, eps]
    # x, y of size [ep]
    for ep in range(eps):
        file_name = 'Data/ready_data/Subject_{}_elec_{}_speed_{:.2f}_width_{:.2f}/ep_{0:0>3}'.format(subject, EEG_elec, speed, width, ep)
        np.save(series_readings[:,:,ep], file_name+'_readings')
        np.save(series_labels[:,:,ep], file_name+'_labels')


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