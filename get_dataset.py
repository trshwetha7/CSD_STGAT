""" download and process dataset
author: Chris Liu
"""

import numpy as np
import torch
from torch.utils.data.dataset import Dataset
from os import walk
from modules.denoise import GraphDenoiser
import os
import urllib.request
import tarfile
import dgl
import scipy
import sklearn
import networkx as nx
from dtw import dtw
from numpy.linalg import norm
from modules.utils import stack_batch_graph
from modules.neighborhood_sampling import GraphSampler
from modules.utils import print_progress_bar
from modules.render_CSD import VisualizerCSD

N = 340  # number of sensors
T = 749  # number of time steps
num_episodes = 150
url = 'https://cmu.box.com/shared/static/ld6pegdox483zkjkl40eo45hndzw4w2g.tar'  # dataset url


def get_data_mtx(dataset):
    data = []
    for (_, v) in dataset.file_dict.items():
        data.append(v[0])
    data = torch.cat(data, dim=0).numpy()
    return data


def get_label_mtx(dataset):
    label = []
    for (_, v) in dataset.file_dict.items():
        label.append(v[1])
    label = torch.cat(label, dim=0).numpy()
    return label


def set_label_mtx(dataset, label):
    for i in range(len(dataset.episode_lst)):
        dataset.file_dict[dataset.episode_lst[i]] = (
            dataset.file_dict[dataset.episode_lst[i]][0], torch.from_numpy(label[i * N:(i + 1) * N, :]))


def set_data_mtx(dataset, data):
    if len(data.shape) == 3:
        for i in range(len(dataset.episode_lst)):
            dataset.file_dict[dataset.episode_lst[i]] = (torch.from_numpy(
                data[i * N:(i + 1) * N, :, :]).float(), dataset.file_dict[dataset.episode_lst[i]][1])
    else:
        for i in range(len(dataset.episode_lst)):
            dataset.file_dict[dataset.episode_lst[i]] = (torch.from_numpy(
                data[i * N:(i + 1) * N, :, :, :]).float(), dataset.file_dict[dataset.episode_lst[i]][1])


class DatasetCSD(Dataset):
    def __init__(
            self,
            episode_lst=[],
            file_dict=None,
            alpha=10,
            downsample=0,
            transform='',
            max_episodes=-1,
            invalid_tail=0,
            g_params={}):
        """ Creates and initializes a dataset
        Args:
            file_dict: Used to create split datasets. Please leave it
            blank if you are creating a new file_dict.

            episode_lst: A list to specify which episode to include in dataset.
            If left blank, all episodes will be included.

            alpha: The tuning parameter for denoising.

            downsample: The downsampling constant. If not zero, will
            downsample with this rate for input during train & eval

            transform: The transform for dataset. Will be fitted on the training set
            and transforms the val and test using the statistics of training set.

            max_episodes: The maximum number of graphs unloaded from raw .txt file. Use
            a small number if you have limited disk space.
        """
        super(DatasetCSD, self).__init__()
        assert file_dict is None or (
            file_dict is not None and len(episode_lst) == len(file_dict))
        assert max_episodes <= num_episodes

        root_path = os.getcwd() + '/Data/ready_data/'
        if not os.path.exists(root_path):
            os.makedirs(root_path)

        self.transform = transform
        self.name = 'CSD_dataset'
        self.perm = None
        self.root_path = root_path
        self.episode_lst = episode_lst
        self.downsample = downsample
        self.classes = 4
        self.invalid_tail = invalid_tail
        if file_dict is None:
            if len(episode_lst) == 0:
                if max_episodes == -1:
                    self.episode_lst = list(range(num_episodes))
                else:
                    self.episode_lst = list(range(max_episodes))
            self.file_dict = {}
            # First will get a dict of all the files in the specified directory
            for (root, _, filenames) in walk(root_path):
                for filename in filenames:
                    if 'dist' in filename:
                        dist_mtx = get_dist_mtx(os.path.join(root, filename))
                        self.adj = self.create_adj(dist_mtx, g_params)
                        self.graph_denoiser = GraphDenoiser(self.adj, alpha)
                    elif 'ep' in filename:
                        ep_id = int(filename[2:5])
                        if ep_id in self.episode_lst:
                            self.file_dict[ep_id] = os.path.join(
                                root, filename)

            # If list is empty, will download the files from box and process
            # again.
            if len(self.file_dict) == 0:
                print('Data not found. Downloading...')
                filename = os.path.join(root_path, 'temp.tar')
                urllib.request.urlretrieve(url, filename)
                print('Finished downloading to ' + filename)
                # Downloaded file will be an archive file. Need to unpack it
                # first.
                print('Unpacking archive...')
                tar_temp = tarfile.open(filename)
                tar_temp.extractall(root_path)
                tar_temp.close()
                print('Finished unpacking.')
                # After finishing with unpacking, will delete the archive file.
                os.remove(filename)

                process_csv_to_pt(self.root_path, max_graphs=max_episodes)
                self.__init__(
                    episode_lst=episode_lst,
                    file_dict=None,
                    alpha=alpha,
                    downsample=downsample,
                    transform=transform,
                    max_episodes=max_episodes,
                    invalid_tail=invalid_tail,
                    g_params=g_params)
                return

            self.read()

        else:
            self.episode_lst = list(file_dict.keys())
            self.file_dict = file_dict

    def transform_neighb_sample(self,  g_s, params, device):
        """
        """
        data = get_data_mtx(self)
        new_data = g_s.batch_neighb_feat(data, params['aggre'], device)
        set_data_mtx(self, new_data)

    def fit_neighb_sample(self, params):
        g_s = GraphSampler(self, params['top_eig'], params['neighb_size'], params['neighb_GFT'])
        return g_s

    def transform_dataset(self, test_set, val_set):
        """ Transform the datasets using
            statistics of training set
        """
        # First construct the data matrix
        data_train = get_data_mtx(self)
        data_val = get_data_mtx(val_set)
        data_test = get_data_mtx(test_set)

        dim_3 = data_train.shape[2]
        dim_4 = data_train.shape[3]

        # Carry out transformations in order
        # Transform self, then use its stats to transform test and val
        # Store the transformations
        if 'power' in self.transform:
            for dim_imagine in range(dim_4):
                for dim in range(dim_3):
                    tr_train = sklearn.preprocessing.PowerTransformer(
                        standardize=False)
                    tr_train.fit(data_train[:, :, dim, dim_imagine])
                    data_train[:, :, dim, dim_imagine] = tr_train.transform(
                        data_train[:, :, dim, dim_imagine])

                    tr_test = sklearn.preprocessing.PowerTransformer(
                        standardize=False)
                    tr_test.fit(data_test[:, :, dim, dim_imagine])
                    data_test[:, :, dim, dim_imagine] = tr_test.transform(data_test[:, :, dim, dim_imagine])

                    tr_val = sklearn.preprocessing.PowerTransformer(
                        standardize=False)
                    tr_val.fit(data_val[:, :, dim, dim_imagine])
                    data_val[:, :, dim, dim_imagine] = tr_val.transform(data_val[:, :, dim, dim_imagine])

        transforms = []
        if 'standard' in self.transform:
            transforms.append(sklearn.preprocessing.StandardScaler())
        if 'normal' in self.transform:
            transforms.append(sklearn.preprocessing.MinMaxScaler())

        for tr in transforms:
            for dim_imagine in range(dim_4):
                for dim in range(dim_3):
                    tr.fit(data_train[:, :, dim, dim_imagine].reshape(-1, 1))
                    data_train[:, :, dim, dim_imagine] = tr.transform(
                        data_train[:, :, dim, dim_imagine].reshape(-1, 1)).reshape(data_train.shape[0], data_train.shape[1])
                    data_test[:, :, dim, dim_imagine] = tr.transform(
                        data_test[:, :, dim, dim_imagine].reshape(-1, 1)).reshape(data_test.shape[0], data_test.shape[1])
                    data_val[:, :, dim, dim_imagine] = tr.transform(
                        data_val[:, :, dim, dim_imagine].reshape(-1, 1)).reshape(data_val.shape[0], data_val.shape[1])

        set_data_mtx(self, data_train)
        set_data_mtx(test_set, data_test)
        set_data_mtx(val_set, data_val)

    def get_adj(self):
        return self.adj

    def create_adj(self, dist_mtx, params):
        """ Returns the adjacency matrix
        Returns:
            adj: the adjacency matrix of the dataset.
        """
        if params == {}:  # Default graph option
            params['type'] = 'thresholded_gaussian'
            params['threshold'] = 30
            params['normalize'] = 'norm_lap'
            params['self_loop'] = False

        if params['type'] == 'thresholded_gaussian':
            threshold = params['threshold']
            sigma = np.std(dist_mtx)
            new = np.exp(-1 * np.square(dist_mtx) / sigma)
            new[dist_mtx > threshold] = 0

            # Remove the diagonal 1's
            new[np.arange(340), np.arange(340)] = 0

            # Normalize largest eigenvalue to 1
            eig, _ = np.linalg.eigh(new)
            new = new / eig.max()

        elif params['type'] == 'inverse_exponent':
            pass

        if params['normalize'] is not None:
            G = nx.from_numpy_matrix(new)
            if params['normalize'] == 'lap':
                new = nx.linalg.laplacianmatrix.laplacian_matrix(G).toarray()
            elif params['normalize'] == 'norm_lap':
                new = nx.linalg.laplacianmatrix.normalized_laplacian_matrix(G).toarray()
            elif params['normalize'] == 'bethe_hessian':
                r = params['hessian_param']
                new = nx.linalg.bethehessianmatrix.bethe_hessian_matrix(G, r).toarray()

        if params['self_loop']:
            new[np.arange(340), np.arange(340)] = 1

        return new

    def denoise(self, x=None):
        """ Denoises the dataset's observations
        Args:
            x: matrix of shape [N, *]. Optional. If not provided,
                will denoise the observations in the dataset.
        """
        if x is None:
            for (k, v) in self.file_dict.items():
                x_new = self.graph_denoiser.denoise(v[0])
                self.file_dict[k] = (x_new, v[1])
        else:
            return self.graph_denoiser.denoise(x)

    def get_dgl_graph(self):
        """ Returns the DGL graph
        Returns:
            adj: the DGL graph of the dataset.
        """
        g = dgl.DGLGraph()
        g_get = self.adj
        sp_mtx = scipy.sparse.coo_matrix(g_get)
        g.from_scipy_sparse_matrix(sp_mtx)
        return g

    def shrink_class(self, classes):
        """ Shrinks the classes into 2 or 3
        Args:
            classes: The target class number to shrink to. If 3,
                will shrink class 3 into class 2. If 2, will shrink 2 and 3
                into 1.
        """
        self.classes = classes
        for (k, v) in self.file_dict.items():
            temp = v[1]
            temp[temp == 3] = 1
            if classes == 2:
                temp[temp == 2] = 1
            self.file_dict[k] = (v[0], temp)

    def split(self, lst):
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
        new = DatasetCSD(
            new_episode_lst,
            file_dict=new_file_dict,
            transform=self.transform,
            downsample=self.downsample)
        new.adj = self.adj
        new.classes = self.classes
        if hasattr(self, 'graph_denoiser'):
            new.graph_denoiser = self.graph_denoiser
        return new

    def __len__(self):
        """ Returns the length of the dataset
        Returns:
            len: the length of the dataset
        """
        return len(self.file_dict)

    def process_arguments(self, args):
        in_feat = 1
        classes = 4
        mult = 1

        dataset = self

        # If complex features are involved, the real and imaginary parts are treated
        # as separate features
        if not args.no_denoise:
            dataset.denoise()
        if args.append_diff_feat:
            dataset.append_diff_feat()
            in_feat = 3
        if not args.no_v_shuffle:
            dataset.vertical_shuffle()
        if args.use_neighb_sampling:
            assert args.no_v_shuffle

        # dataset.summarize()

        if args.classes != 4:
            classes = args.classes
            dataset.shrink_class(args.classes)
        if args.dft:
            mult = 2
        if args.use_neighb_sampling:
            if not args.no_neighb_GFT:
                mult = 2
            if args.top_eig:
                mult = mult * args.top_eig

        if not args.no_weight_balancing:
            weight_balancing = dataset.weight_balance()
        else:
            weight_balancing = torch.tensor([1.0] * classes)

        DGL_g = dataset.get_dgl_graph()
        g = dataset.get_adj()
        V = VisualizerCSD()

        return in_feat, classes, mult, weight_balancing, DGL_g, g, V

    def read(self):
        # TODO: IMPROVE SPEED
        print_progress_bar(0,
                           len(self.episode_lst),
                           prefix='\nReading files:\t',
                           suffix='Complete',
                           length=50)
        for ep in self.episode_lst:
            filename = self.file_dict[ep]
            tup = torch.load(filename)
            print_progress_bar(ep + 1,
                               len(self.episode_lst),
                               prefix='Reading files:\t',
                               suffix='Complete',
                               length=50)
            if self.invalid_tail == 0:
                self.file_dict[ep] = tup
            else:
                temp = tup[0][:, :-1 * self.invalid_tail, :].unsqueeze(2)
                self.file_dict[ep] = (
                    temp, tup[1][:, :-1 * self.invalid_tail])

        return self

    def append_diff_feat(self):
        """ Append 1st, 2nd difference as features
        """
        degs = [1, 2]
        for ep in self.episode_lst:
            diffs = []
            x, y = self.file_dict[ep]
            new_x = x.squeeze(2).squeeze(2).numpy()
            for deg in degs:
                diff_new = np.diff(new_x, deg)
                diffs.append(np.expand_dims(np.concatenate(
                    [diff_new, np.zeros((N, deg))], axis=1), 2))
                # Pad zeros at the end
            new_x = np.expand_dims(new_x, 2)
            new_x = np.concatenate([new_x, *diffs], axis=2)
            new_x = torch.tensor(new_x)
            new_x = new_x.unsqueeze(3)
            self.file_dict[ep] = (new_x, y)

    def vertical_shuffle(self):
        """Vertically shuffles the dataset. Destroys the neighbor relationship (adjacency matrix has wrong index).
           Used for approaches that do not use graph for shuffling samples
        """
        # Collect all the data in a tensor and shuffle all rows
        total_x = get_data_mtx(self)
        total_y = get_label_mtx(self)

        perm = torch.randperm(total_x.shape[0])
        self.perm = perm

        total_x = total_x[perm, :, :]
        total_y = total_y[perm, :]

        set_data_mtx(self, total_x)
        set_label_mtx(self, total_y)

    def restore_v_shuffle(self):
        # Collect all the data in a tensor and reverse shuffle all rows
        total_x = get_data_mtx(self)
        total_y = get_label_mtx(self)

        perm = self.perm
        new_x = torch.zeros(total_x.shape)
        new_y = torch.zeros(total_y.shape)
        for i in range(len(self.perm)):
            new_x[i, :, :] = total_x[perm[i], :, :, :]
            new_y[i, :] = total_y[perm[i], :]

        set_data_mtx(self, new_x)
        set_label_mtx(self, new_y)

    def __getitem__(self, idx):
        ep_id = self.episode_lst[idx]
        tup = self.file_dict[ep_id]
        return {'x': tup[0], 'y': tup[1]}

    def summarize(self):
        """
        This function prints out a summary of the dataset.
        (Call after .read())
        """
        print('------------\nDataset summary:')
        if self.classes == 4:
            print(
                "{:9s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s}".format(
                    'Episode',
                    'x Mean',
                    'x Min',
                    'x Max',
                    'x Std',
                    "y 0's ratio",
                    "y 1's ratio",
                    "y 2's ratio",
                    "y 3's ratio"))
        else:
            print(
                "{:9s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s}".format(
                    'Episode',
                    'x Mean',
                    'x Min',
                    'x Max',
                    'x Std',
                    "y 0's ratio",
                    "y 1's ratio",
                    "y 2's ratio"))
        for k, v in self.file_dict.items():
            (x, y) = v
            x_mean = x.mean()
            x_min = x.min()
            x_max = x.max()
            x_std = x.std()
            y_0_count = (y == 0).sum().item()
            y_1_count = (y == 1).sum().item()
            y_2_count = (y == 2).sum().item()
            if self.classes == 4:
                y_3_count = (y == 3).sum().item()
                all_num = y_0_count + y_1_count + y_2_count + y_3_count
                print(
                    "{:6d} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f}".format(
                        k,
                        x_mean,
                        x_min,
                        x_max,
                        x_std,
                        y_0_count /
                        all_num,
                        y_1_count /
                        all_num,
                        y_2_count /
                        all_num,
                        y_3_count /
                        all_num))
            else:
                all_num = y_0_count + y_1_count + y_2_count
                print(
                    "{:6d} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f} {:8.5f}".format(
                        k,
                        x_mean,
                        x_min,
                        x_max,
                        x_std,
                        y_0_count /
                        all_num,
                        y_1_count /
                        all_num,
                        y_2_count /
                        all_num))

    def weight_balance(self):
        """
        weight balancing for unbalanced classification problem
        For details see https://towardsdatascience.com/handling-imbalanced-datasets-in-deep-learning-f48407a0e758
        :return: weights for each class
        """
        counts = [0] * self.classes
        for _, v in self.file_dict.items():
            (_, y) = v
            for i in range(self.classes):
                counts[i] += (y == i).sum().item()
        M = max(counts)
        l = [M / i for i in counts]
        return torch.tensor(l)


def create_dtw_dist_mtx(
        transform='standard,normal',
        invalid_tail=80,
        window_len=100):
    """ This function takes the path of CSD data and creates the
        DTW matrices between them for each period of CSD.
        Args:
        transform: The transformation to apply to the episodes' reading.
        invalid_tail: The number of trailing elements to remove.
        window_len: The length of the window.
    """
    dataset = DatasetCSD(invalid_tail=invalid_tail, transform=transform)

    for episode_id in range(len(dataset)):
        episode = dataset[episode_id]
        x_total = episode['x'].numpy()
        total_steps, feats = x_total.shape[1] - window_len, x_total.shape[2]
        # Create a tensor of size 340 x 340 x steps x features for storing
        # distance
        ep_res = np.zeros((340, 340, total_steps, feats))
        for feat in range(feats):
            for time_step in range(total_steps):
                for from_node in range(340):
                    for to_node in range(340):
                        if from_node >= to_node:
                            continue
                        # Since distance is symmetric, only create an upper
                        # triangular with a diag

                        # Populate the matrix using distance calculated from
                        # time series
                        ep_res[from_node, to_node, time_step, feat], _, _, _ = dtw(
                            x_total[from_node, time_step: (time_step + 1) * window_len, feat, 0],
                            x_total[to_node, time_step: (time_step + 1) * window_len, feat, 0],
                            dist=lambda x, y: norm(x - y, ord=1))

                # Convert the upper triangle + diagonal to a symmetric matrix
                il = np.tril_indices(340)
                temp = ep_res[:, :, time_step, feat]
                temp[il] = temp.T[il]
                ep_res[:, :, time_step, feat] = temp
        if episode_id < 10:
            num = '00' + str(episode_id)
        elif episode_id < 100:
            num = '0' + str(episode_id)
        else:
            num = str(episode_id)
        filename = dataset.root_path + num + '_' + str(window_len)
        np.save(ep_res, filename)


def process_csv_to_pt(path, max_graphs=-1):
    """
    This function takes the time series specified by a csv file,
    and convert every session of time series into a single .pt file.
    """
    path_source = path + 'series.txt'
    series = get_datalist(path_source)
    if max_graphs != -1:
        series = series[:max_graphs]
    L = len(series)
    for i in range(L):
        print_progress_bar(
            i,
            L,
            prefix='Converting to .pt:\t',
            suffix='Complete',
            length=50)
        series_single = series[i]
        if i <= 9:
            filename = 'ep00' + str(i) + '.pt'
        elif i <= 99:
            filename = 'ep0' + str(i) + '.pt'
        else:
            filename = 'ep' + str(i) + '.pt'
        torch.save(series_single, os.path.join(path, filename))


def get_series(path_series):
    """
    This function reads csv files and returns a multidimensional
    numpy array of parsed data.
    """
    matrix = np.genfromtxt(path_series, delimiter=',')
    matrix = torch.from_numpy(matrix)
    series = torch.zeros([N, T, 2, num_episodes])  # 2 is for x, y

    assert matrix.shape[0] == N * 2
    assert matrix.shape[1] == T * num_episodes

    for graph_id in range(num_episodes):
        series[:, :, 0, graph_id] = matrix[:N,
                                           graph_id * T: (graph_id + 1) * T]
        series[:, :, 1, graph_id] = matrix[N:2 * N,
                                           graph_id * T: (graph_id + 1) * T]

    return series


def get_dist_mtx(path_dist):
    mtx = np.genfromtxt(path_dist, delimiter=',')
    return mtx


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

    origins = range(num_episodes)
    for origin in origins:
        data_list.append((series[:, :, 0, origin].unsqueeze(
            2), series[:, :, 1, origin].long()))
    return data_list
