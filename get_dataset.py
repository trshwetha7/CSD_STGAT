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
num_graphs = 150
url = 'https://cmu.box.com/shared/static/zhqdxd1g14f5t50nhbv7zc53zgko5c2g.tar' 

def printProgressBar (iteration, total, prefix = '', suffix = '', decimals = 1, length = 100, fill = '█', printEnd = "\r"):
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
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print('\r%s |%s| %s%% %s' % (prefix, bar, percent, suffix), end = printEnd)
    # Print New Line on Complete
    if iteration == total: 
        print()

class CSD_dataset(Dataset):
    def __init__(self, root_path='', episode_lst=[], file_dict=None, alpha=10, downsample=0):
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
        self.perm = None
        self.root_path = root_path
        self.episode_lst = episode_lst
        self.read_file = False #A boolean variable to indicate whether files had been read
        self.downsample = downsample
        if file_dict == None:
            if len(episode_lst) == 0:
                self.episode_lst = list(range(num_graphs))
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
            
            self.read()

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

            self.file_dict[k] = (new_x, v[1])

    def get_adj(self):
        """ Returns the adjacency matrix
        Returns:
            adj: the adjacency matrix of the dataset.
        """
        g = self.adj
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
                self.file_dict[k] = ( x_new,v[1] )
        else:
            return  self.graph_denoiser.denoise(v[0])
    
    def get_DGL_graph(self,batch_size):
        """ Returns the DGL graph
        Returns:
            adj: the DGL graph of the dataset.
        """
        g = dgl.DGLGraph()
        g_get = self.adj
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

        printProgressBar(0, len(self.episode_lst), prefix = 'Reading files:\t', suffix = 'Complete', length = 50)
        for ep in self.episode_lst:
            filename = self.file_dict[ep]
            tup = torch.load( filename )
            printProgressBar(ep + 1, len(self.episode_lst), prefix = 'Reading files:\t', suffix = 'Complete', length = 50)
            if self.downsample == 0:
                self.file_dict[ep] = tup
            else:
                tup_new = (
                    tup[0][:,::self.downsample], 
                    tup[1][:,::self.downsample]
                    )
                self.file_dict[ep] = tup_new
        return self
    
    def vertical_shuffle(self):
        """Vertically shuffles the dataset. Destroys the neighbor relationship.
        """
        assert self.read_file
        #Collect all the data in a tensor and shuffle all rows
        lst_data_x = []
        lst_data_y = []
        for i in self.episode_lst:
            lst_data_x.append( self.file_dict[i][0] )
            lst_data_y.append( self.file_dict[i][1] )
        
        total_x = torch.cat( lst_data_x, dim=0 )
        total_y = torch.cat( lst_data_y, dim=0 )

        perm = torch.randperm( total_x.shape[0] )
        self.perm = perm

        total_x = total_x[perm,:]
        total_y = total_y[perm,:]

        for i in range(len(self.episode_lst)):
            self.file_dict[self.episode_lst[i]] = (total_x[i*N:(i+1)*N,:,:],total_y[i*N:(i+1)*N,:])
        
    def restore_v_shuffle(self):
        raise NotImplementedError('Restoration not implemented')

    def __getitem__(self, idx):
        assert self.read_file 
        ep_id = self.episode_lst[idx]
        tup = self.file_dict[ep_id]
        return {'x':tup[0],'y':tup[1]}

    def summarize(self):
        """
        This function prints out a summary of the dataset. 
        (Call after .read())
        """
        print( '------------\nDataset summary:' )
        print ("{:9s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s}".format('Episode','x Mean','x Min',
            'x Max','x Std',"y 0's ratio","y 1's ratio","y 2's ratio","y 3's ratio"))
        for k, v in self.file_dict.items():
            (x, y) = v
            x_mean = x.mean()
            x_min = x.min()
            x_max = x.max()
            x_std =  x.std()
            y_0_count = (y==0).sum().item()
            y_1_count = (y==1).sum().item()
            y_2_count = (y==2).sum().item()
            y_3_count = (y==3).sum().item()
            all_num = y_0_count + y_1_count + y_2_count + y_3_count
            print("{:6d} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f}".format(
                k, x_mean, x_min, x_max, x_std, y_0_count/all_num, y_1_count/all_num, y_2_count/all_num, y_3_count/all_num
            ))
    
    def weight_balance(self):
        #Assumes 4 classes
        y_0_count = 0
        y_1_count = 0
        y_2_count = 0
        y_3_count = 0
        for _, v in self.file_dict.items():
            (_, y) = v
            y_0_count += (y==0).sum().item()
            y_1_count += (y==1).sum().item()
            y_2_count += (y==2).sum().item()
            y_3_count += (y==3).sum().item()
        M = max( y_0_count, y_1_count, y_2_count, y_3_count )
        l = [ M/y_0_count, M/y_1_count, M/y_2_count, M/y_3_count ]
        return torch.tensor(l)

def process_csv_to_pt():
    """
    This function takes the time series specified by a csv file,
    and convert every session of time series into a single .pt file.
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
    Series = torch.zeros( [N,T,2,num_graphs] ) #2 is for x, y

    assert matrix.shape[0] == N * 2
    assert matrix.shape[1] == T * num_graphs

    for graph_id in range(num_graphs):
        Series[ :,:,0,graph_id ] = matrix[ :N,      graph_id*T : (graph_id+1)*T ]
        Series[ :,:,1,graph_id ] = matrix[ N:2*N ,  graph_id*T : (graph_id+1)*T ]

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
        (x, y). (list)
    """
    data_list = []

    series = get_series(path_series)

    origins = range(num_graphs)
    for origin in origins:
        data_list.append(
            (series[:,:,0,origin].unsqueeze(2), series[:,:,1,origin].long())
        )
    return data_list
