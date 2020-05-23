import numpy as np 
import torch
path = '/afs/ece.cmu.edu/usr/xujinl/CSD/Data/ready_data/'
from torch_geometric.data import Data, InMemoryDataset

"""
The dataset is composed of x and y. The x is a matrix of size [num_node_per_graph x num_graphs, sequence_len, 1],
and y is a matrix of size [num_node_per_graph x num_graphs, sequence_len, 1]. Each value is a double.
From the original file, there is a matrix of [[ x1; y_reg1; y_class1 ] , [ x2; y_reg2; y_class2 ], ...] structure.
"""
N = 340
T = 749
num_graphs = 35

class Dataset(InMemoryDataset):
    """
    This is the class of dataset that we use for training. datalist is a python list
    of torch geometric Data object. The collate function will take the datalist 
    and stack each adj matrix to form a large matrix (if there is adjs provided). 
    Pass this dataset into a dataloader for batching.
    """
    def __init__(self,datalist):
        self.name = 'CSD_dataset'
        super(Dataset, self).__init__(datalist)
        data, slices = self.collate(datalist)
        self.data = data 
        self.slices = slices  
        self.transform = None

    def __repr__(self):
        return '{}({})'.format(self.name, len(self))

def get_matrices():
    matrix = np.genfromtxt( path+'series.txt', delimiter=',' )
    Adj = np.genfromtxt( path+'adj.txt', delimiter=',' )
    Series = np.zeros( [N,T,3,num_graphs] ) #3 is for x, y_reg, y_class

    assert matrix.shape[0] == N * 3
    assert matrix.shape[1] == T * num_graphs

    for graph_id in range(num_graphs):
        Series[ :,:,0,graph_id ] = matrix[ :N,      graph_id*T : (graph_id+1)*T ]
        Series[ :,:,1,graph_id ] = matrix[ N:2*N ,  graph_id*T : (graph_id+1)*T ]
        Series[ :,:,2,graph_id ] = matrix[ 2*N:3*N, graph_id*T : (graph_id+1)*T ]

    max = Series.max()
    min = Series.min()
    Series = (Series - min) / (max - min)

    return Series, Adj

def get_dataset(origins=[]):
    """
    Choose from one of many rotated CSD EEG signal.
    Origins specifies which origins to use. 
    If left empty, will return all. If filled with integers, will return the 
    dataset formed by specified origins. Origins values range: 0-34.
    """
    data_list = []
    series, adj = get_matrices()
    series = torch.from_numpy(series)
    adj = torch.from_numpy(adj)
    if len(origins)==0:
        origins = range(num_graphs)
    for origin in origins:
        data_list.append(
            Data(x=series[:,:,0,origin].unsqueeze(2), y_reg=series[:,:,1,origin],y_class=series[:,:,2,origin].long())
        )
    dataset = Dataset(data_list)
    return dataset, adj
