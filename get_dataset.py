import numpy as np 
import torch
from torch.utils.data.dataset import Dataset
from os import walk
from denoise import graph_denoiser
import os
import urllib.request
import tarfile
import dgl
import scipy

N = 340
T = 749
num_graphs = 50
url = 'https://cmu.box.com/shared/static/zhqdxd1g14f5t50nhbv7zc53zgko5c2g.tar' 

class CSD_dataset(Dataset):
    def __init__(self, root_path='.', episode_lst=[], file_dict=None, alpha=10, downsample=0):
        """ Creates and initializes a dataset
        Args:
            root_path: The directory from which it will look for data 
            and download to if no data is found.
            file_dict: Used to create splitted datasets. Please leave it
            blank if you are creating a new file_dict.
            episode_lst: A list to specify which episode to include in dataset. 
            If left blank, will include all episodes.
            alpha: The tuning parameter for denoising.
        """
        super(CSD_dataset, self).__init__()
        assert file_dict==None or (file_dict!=None and len(episode_lst) == len(file_dict))

        self.name = 'CSD_dataset'
        self.root_path = root_path
        self.episode_lst = episode_lst
        self.read_file = False #A boolean variable to indicate whether files had been read
        self.downsample = downsample
        if file_dict == None:
            if len(episode_lst) == 0:
                self.episode_lst = range(num_graphs)
            self.file_dict = {}
            #First will get a dict of all the files in the specified directory
            for (root,_,filenames) in walk(root_path):
                for filename in filenames:
                    if 'adj' in filename:
                        self.adj = get_adj(os.path.join(root, filename))
                        self.graph_denoiser = graph_denoiser(self.adj, alpha)
                    elif 'ep' in filename:
                        ep_id = int(filename[2:4])
                        if ep_id in self.episode_lst:
                            self.file_dict[ep_id] = os.path.join(root,filename)
                        
            #If list is empty, will download the files from box and process again.
            if len(self.file_dict) == 0:
                print('Data not found. Downloading...')
                filename = os.path.join(root_path,'temp.tar')
                urllib.request.urlretrieve( url, filename )
                print('Finished downloading to '+filename)
                #Downloaded file will be an archive file. Need to unpack it first.
                print('Unpacking archive...')
                tar_temp = tarfile.open(filename)
                tar_temp.extractall(root_path)
                tar_temp.close()
                print('Finished unpacking.')
                #After finishing with unpacking, will delete the archive file.
                os.remove(filename)
                self.__init__(root_path,episode_lst)

        else:
            self.episode_lst = list( file_dict.keys() )
            self.file_dict = file_dict
            self.read_file = True

    def normalize_dataset(self):
        """ Normalizes the dataset using
            statistics of training set
        """
        assert self.read_file
        for (k, v) in self.file_dict.items():
            x = v[0]
            Ma = x.max()
            Mi = x.min()
            new_x = (x-Mi)/(Ma-Mi)

            y = v[1]
            Ma = y.max()
            Mi = y.min()
            new_y = (y-Mi)/(Ma-Mi)

            self.file_dict[k] = (new_x, new_y, v[2])

    def get_adj(self):
        """ Returns the adjacency matrix
        Returns:
            adj: the adjacency matrix of the dataset.
        """
        g = self.adj
        #g = np.eye(self.adj.shape[0])
        return g
    
    def denoise(self,x=None):
        """ Denoises the dataset's observations
        Args: 
            x: matrix of shape [N, *]. Optional. If not provided,
            will denoise the observations in the dataset.
        """
        assert self.read_file
        if x==None:
            for (k, v) in self.file_dict.items():
                x_new = self.graph_denoiser.denoise(v[0].squeeze(2)).unsqueeze(2)
                self.file_dict[k] = ( x_new,v[1],v[2] )
        else:
            return  self.graph_denoiser.denoise(v[0])
    
    def get_DGL_graph(self,batch_size):
        """ Returns the DGL graph
        Returns:
            adj: the DGL graph of the dataset.
        """
        g = dgl.DGLGraph()
        g_get = self.adj
        # g_get = np.eye(self.adj.shape[0])
        sp_mtx = scipy.sparse.coo_matrix(g_get)
        g.from_scipy_sparse_matrix( sp_mtx )
        return g

    def split(self,lst):
        """ Creates a subset of the dataset.
        Args: 
            lst: The indexing to use when creating a new dataset. 
                 Episodes in the episode list will be selected by the index.
        
        Returns:
            new: The smaller dataset
        """
        new_file_dict = {}
        new_episode_lst = []
        for i in lst:
            if isinstance(i, torch.LongTensor):
                i = i.item()
            ep_id = self.episode_lst[i]
            new_file_dict[i] = self.file_dict[ep_id]
            new_episode_lst.append(ep_id)
        return CSD_dataset( self.root_path, new_episode_lst, file_dict=new_file_dict )

    def __len__(self):
        """ Returns the length of the dataset
        Returns:
            len: the length of the dataset
        """
        return len(self.file_dict)
    
    def read(self):
        self.read_file = True
        for ep in self.episode_lst:
            filename = self.file_dict[ep]
            tup = torch.load( filename )
            if self.downsample == 0:
                self.file_dict[ep] = tup
            else:
                tup_new = (
                    tup[0][:,::self.downsample], 
                    tup[1][:,::self.downsample], 
                    tup[2][:,::self.downsample]
                    )
                self.file_dict[ep] = tup_new
        return self

    def __getitem__(self, idx):
        assert self.read_file 
        ep_id = self.episode_lst[idx]
        tup = self.file_dict[ep_id]
        return {'x':tup[0],'y_reg':tup[1],'y_class':tup[2]}

    def summarize(self):
        """
        This function prints out a summary of the dataset. 
        (Call after .read())
        """
        print( '------------\nDataset summary:' )
        print ("{:9s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:12s} {:12s} {:12s} {:12s}".format('Episode','x Mean','y Mean','x Min',
            'y Min','x Max','y Max','x Std','y Std',"y 0's count","y 1's count","y 0's ratio","y 1's ratio"))
        for k, v in self.file_dict.items():
            (x, y_reg, y_class) = v
            x_mean = x.mean()
            y_mean = y_reg.mean()
            x_min = x.min()
            y_min = y_reg.min()
            x_max = x.max()
            y_max = y_reg.max()
            x_std =  x.std()
            y_std = y_reg.std()
            y_1_count = y_class.sum()
            y_0_count = torch.numel(y_class) - y_class.sum()
            print("{:6d} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:12d} {:12d} {:12.5%} {:12.5%}".format(
                    k, x_mean, y_mean ,x_min , y_min,x_max , y_max,x_std, y_std , 
                    y_1_count, y_0_count, torch.true_divide( y_0_count ,(y_0_count+y_1_count)),
                    torch.true_divide(y_1_count , (y_0_count+y_1_count) )
                ))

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
        print(i,'th file finished')
        torch.save( series_single, os.path.join(to_path, filename) )

def get_series(path_series):
    """
    This function reads csv files and returns a multidimensional
    numpy array of parsed data.
    """
    matrix = np.genfromtxt( path_series, delimiter=',' )
    matrix = torch.from_numpy(matrix)
    Series = torch.zeros( [N,T,3,num_graphs] ) #3 is for x, y_reg, y_class

    assert matrix.shape[0] == N * 3
    assert matrix.shape[1] == T * num_graphs

    for graph_id in range(num_graphs):
        Series[ :,:,0,graph_id ] = matrix[ :N,      graph_id*T : (graph_id+1)*T ]
        Series[ :,:,1,graph_id ] = matrix[ N:2*N ,  graph_id*T : (graph_id+1)*T ]
        Series[ :,:,2,graph_id ] = matrix[ 2*N:3*N, graph_id*T : (graph_id+1)*T ]

    return Series

def get_adj( path_adj ):
    Adj = np.genfromtxt( path_adj, delimiter=',' )
    return Adj

def get_datalist(path_series):
    """ Parses the CSD reecording csv file at path_series.
    Args:
        path_series: The path to the file with recording. (string)
    Returns:
        data_list: A list of tuples of data. Each tuple contains 
        (x, y_reg, y_class). (list)
    """
    data_list = []

    series = get_series(path_series)

    origins = range(num_graphs)
    for origin in origins:
        data_list.append(
            (series[:,:,0,origin].unsqueeze(2), series[:,:,1,origin], series[:,:,2,origin].long())
        )
    return data_list
