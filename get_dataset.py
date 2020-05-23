import numpy as np 
import torch
from torch.utils.data.dataset import Dataset
from os import walk
import os
import urllib.request
import tarfile

N = 340
T = 749
num_graphs = 35
url = '' 

class CSD_dataset(Dataset):
    """
    This is the dataset object for CSD. Since data are big, when initializing 
    will not read the files. Instead, a list of the files will be initialized and 
    files will be read when __get_item__ is called.
    Please leave file_dict blank if you are creating a new file_dict. This is used 
    for splitting an exising dataset into smaller chunks.
    """
    def __init__(self, root_path='.', file_dict=None):
        super(CSD_dataset, self).__init__()
        self.name = 'CSD_dataset'
        self.root_path = root_path
        if file_dict == None:
            self.episode_lst = range(num_graphs)
            self.file_dict = {}
            #First will get a dict of all the files in the specified directory
            for (root,_,filenames) in walk(root_path):
                for filename in filenames:
                    if 'adj' in filename:
                        self.adj = get_adj(os.path.join(root, filename))
                    elif 'ep' in filename:
                        ep_id = int(filename[2:4])
                        self.file_dict[ep_id] = os.path.join(root,filename)
                        
            #If list is empty, will download the files from google drive and process again.
            if len(self.file_dict) == 0:
                print('Data not found. Downloading...')
                filename = os.path.join(root_path,'temp.tar')
                urllib.request.urlretrieve( url, filename )
                #Downloaded file will be an archive file. Need to unpack it first.
                tar_temp = tarfile.open(filename)
                tar_temp.extractall(root_path)
                tar_temp.close()
                #After finishing with unpacking, will delete the archive file.
                os.remove(filename)
                self.__init__(root_path)
        else:
            self.episode_lst = list( file_dict.keys() )
            self.file_dict = file_dict

    def get_adj(self):
        return self.adj

    def split(self,lst):
        """
        This method creates a new dataset that contains the data specified.
        If a dataset is created by splitting an existing dataset, it CANNOT be split again!
        """
        new_file_dict = {}
        for i in lst:
            if isinstance(i, torch.LongTensor):
                i = i.item()
            new_file_dict[i] = self.file_dict[i]
        return CSD_dataset( self.root_path, file_dict=new_file_dict )

    def __len__(self):
        return len(self.file_dict)

    def __getitem__(self, idx):
        #The files will be .pt files to be loaded be pytorch
        ep = self.episode_lst[idx]
        filename = self.file_dict[ep]
        tup = torch.load( filename )
        return {'x':tup[0],'y_reg':tup[1],'y_class':tup[2]}

def process_csv_to_pt():
    """
    This function takes the time series specified by a csv file,
    and convert every set of time series into a single .pt file.
    """
    path = 'Data/ready_data/series.txt'
    to_path = 'Data/ready_data/'
    series = get_datalist(path)
    for i in range(len(series)):
        series_single = series[i]
        if i <= 9:
            filename = 'ep0'+str(i)+'.pt'
        else:
            filename = 'ep'+str(i)+'.pt'
        torch.save( series_single, os.path.join(to_path, filename) )

def get_series(path_series):
    """
    This function reads csv files and returns a multidimensional
    numpy array of parsed data.
    """
    matrix = np.genfromtxt( path_series, delimiter=',' )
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

    return Series

def get_adj( path_adj ):
    Adj = np.genfromtxt( path_adj, delimiter=',' )
    return Adj

def get_datalist(path_series):
    """
    This function takes the multidimensional numpy array and returns a 
    list of (x, y_reg, y_class) tuples.
    """
    data_list = []

    series = get_series(path_series)
    series = torch.from_numpy(series)

    origins = range(num_graphs)
    for origin in origins:
        data_list.append(
            (series[:,:,0,origin].unsqueeze(2), series[:,:,1,origin], series[:,:,2,origin].long())
        )
    return data_list
