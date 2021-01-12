""" download and process dataset
author: Chris Liu
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data.dataset import Dataset
from os import walk
import os
import dgl
import copy
import scipy
import sklearn.preprocessing
import networkx as nx
from numpy.linalg import norm
from modules.utils import print_progress_bar, stack_batch_graph, secure_loadmat, load_sensor_loc

class DatasetCSD(Dataset):
    def __init__(
            self,
            episode_lst=[],
            dataset_params={},
            file_dict=None,
            transform='',
            max_episodes=-1,
            invalid_tail=0,
            g_params={},
            condense=False):
        """ Creates and initializes a dataset
        """
        super(DatasetCSD, self).__init__()
        assert file_dict is None or (
            file_dict is not None and len(episode_lst) == len(file_dict))

        root_path = os.getcwd() + '/Data/ready_data/'
        if not os.path.exists(root_path):
            os.makedirs(root_path)

        self.transform = transform
        self.name = 'CSD_dataset'
        self.perm = None
        self.root_path = root_path
        self.episode_lst = episode_lst
        self.invalid_tail = invalid_tail
        self.g_params = g_params
        self.adj = None
        self.dataset_params = dataset_params

        if 'subsampling' in dataset_params.keys():
            self.subsampling = dataset_params['subsampling']
        if file_dict is None:
            self.file_dict = {}
            dir_name = dataset_params['dataset_dir']
            if os.path.exists(os.path.join(root_path, dir_name)):
                # First will get a dict of all the files in the specified directory
                for (root, _, filenames) in walk(os.path.join(root_path, dir_name)):
                    for filename in filenames:
                        if 'dist' in filename:
                            dist_mtx = get_dist_mtx(os.path.join(root, filename))
                            self.dist_mtx = dist_mtx
                            self.adj = self.create_adj(g_params)
                        else:
                            name_split = filename.split('.')
                            if name_split[1] != 'mat' or len(name_split) != 2:
                                continue
                            ep_id = int(name_split[0])
                            if condense and ep_id % 10 != 0:
                                continue
                            if ep_id in self.episode_lst or len(self.episode_lst)==0:
                                # If episodes list was left empty, just load everything
                                self.file_dict[ep_id] = os.path.join(
                                        root, filename)

            if len(self.file_dict) != 0:
                self.episode_lst = copy.copy(list(self.file_dict.keys()))
            # If list is empty, will download dataset.
            else:
                print('No data found! Please run download_dataset.py')
                exit(1)

            self.read()

        else:
            self.episode_lst = list(file_dict.keys())
            self.file_dict = file_dict

    def get_feature_mtx(self, ep):
        return self.file_dict[ep][0]

    def get_label_mtx(self, ep):
        return self.file_dict[ep][1]

    def set_label_mtx(self, label, ep):
        temp = self.file_dict[ep]
        self.file_dict[ep] = (
            temp[0],
            label,
            temp[2],
            temp[3],
            temp[4])

    def set_feature_mtx(self, feature, ep):
        temp = self.file_dict[ep]
        self.file_dict[ep] = (
            feature,
            temp[1],
            temp[2],
            temp[3],
            temp[4])

    def transform_dataset(self, test_set, val_set):
        """ Transform the datasets using
            statistics of training set
        """
        wrong_preprocessing = True
        if wrong_preprocessing:
            transforms = []
            if 'standard' in self.transform:
                transforms.append(sklearn.preprocessing.StandardScaler())
            if 'normal' in self.transform:
                transforms.append(sklearn.preprocessing.MinMaxScaler())

            # Training set
            for ep in self.episode_lst:
                for tr in transforms:
                    data_train = self.get_feature_mtx(ep).numpy()
                    tr.fit(data_train[:, :].reshape(-1, 1))
                for tr in transforms:
                    data_train = self.get_feature_mtx(ep).numpy()
                    data_train[:, :] = tr.transform(
                        data_train[:, :].reshape(-1, 1)).reshape(data_train.shape[0], data_train.shape[1])
                    data_train = torch.tensor(data_train)
                    self.set_feature_mtx(data_train, ep)

            if test_set is not None:
                for ep in test_set.episode_lst:
                    for tr in transforms:
                        data_test = test_set.get_feature_mtx(ep).numpy()
                        tr.fit(data_test[:, :].reshape(-1, 1))
                    for tr in transforms:
                        data_test = test_set.get_feature_mtx(ep).numpy()
                        data_test[:, :] = tr.transform(
                            data_test[:, :].reshape(-1, 1)).reshape(data_test.shape[0], data_test.shape[1])
                        data_test = torch.tensor(data_test)
                        test_set.set_feature_mtx(data_test, ep)

            if val_set is not None:
                for ep in val_set.episode_lst:
                    for tr in transforms:
                        data_val = val_set.get_feature_mtx(ep).numpy()
                        tr.fit(data_val[:, :].reshape(-1, 1))
                    for tr in transforms:
                        data_val = val_set.get_feature_mtx(ep).numpy()
                        data_val[:, :] = tr.transform(
                            data_val[:, :].reshape(-1, 1)).reshape(data_val.shape[0], data_val.shape[1])
                        data_val = torch.tensor(data_val)
                        val_set.set_feature_mtx(data_val, ep)

        elif not self.dataset_params['preprocess_each_episode']:
            transforms = []
            if 'standard' in self.transform:
                transforms.append(sklearn.preprocessing.StandardScaler())
            if 'normal' in self.transform:
                transforms.append(sklearn.preprocessing.MinMaxScaler())

            for tr in transforms:
                for ep in self.episode_lst:
                    data_train = self.get_feature_mtx(ep).numpy()
                    tr.partial_fit(data_train[:, :].reshape(-1, 1))

                for ep in self.episode_lst:
                    data_train = self.get_feature_mtx(ep).numpy()
                    data_train[:, :] = tr.transform(
                        data_train[:, :].reshape(-1, 1)).reshape(data_train.shape[0], data_train.shape[1])
                    data_train = torch.tensor(data_train)
                    self.set_feature_mtx(data_train, ep)

            if test_set is not None:
                for tr in transforms:
                    for ep in test_set.episode_lst:
                        data_test = test_set.get_feature_mtx(ep).numpy()
                        data_test[:, :] = tr.transform(
                            data_test[:, :].reshape(-1, 1)).reshape(data_test.shape[0], data_test.shape[1])
                        data_test = torch.tensor(data_test)
                        test_set.set_feature_mtx(data_test, ep)

            if val_set is not None:
                for tr in transforms:
                    for ep in val_set.episode_lst:
                        data_val = val_set.get_feature_mtx(ep).numpy()
                        data_val[:, :] = tr.transform(
                            data_val[:, :].reshape(-1, 1)).reshape(data_val.shape[0], data_val.shape[1])
                        data_val = torch.tensor(data_val)
                        val_set.set_feature_mtx(data_val, ep)

        else:
            transforms = []
            if 'standard' in self.transform:
                transforms.append(sklearn.preprocessing.StandardScaler())
            if 'normal' in self.transform:
                transforms.append(sklearn.preprocessing.MinMaxScaler())

            # Training set
            for tr in transforms:
                for ep in self.episode_lst:
                    data_train = self.get_feature_mtx(ep).numpy()
                    tr.fit(data_train[:, :].reshape(-1, 1))
                    data_train[:, :] = tr.transform(
                        data_train[:, :].reshape(-1, 1)).reshape(data_train.shape[0], data_train.shape[1])
                    data_train = torch.tensor(data_train)
                    self.set_feature_mtx(data_train, ep)

            if test_set is not None:
                for tr in transforms:
                    for ep in test_set.episode_lst:
                        data_test = test_set.get_feature_mtx(ep).numpy()
                        tr.fit(data_test[:, :].reshape(-1, 1))
                        data_test[:, :] = tr.transform(
                            data_test[:, :].reshape(-1, 1)).reshape(data_test.shape[0], data_test.shape[1])
                        data_test = torch.tensor(data_test)
                        test_set.set_feature_mtx(data_test, ep)

            if val_set is not None:
                for tr in transforms:
                    for ep in val_set.episode_lst:
                        data_val = val_set.get_feature_mtx(ep).numpy()
                        tr.fit(data_val[:, :].reshape(-1, 1))
                        data_val[:, :] = tr.transform(
                            data_val[:, :].reshape(-1, 1)).reshape(data_val.shape[0], data_val.shape[1])
                        data_val = torch.tensor(data_val)
                        val_set.set_feature_mtx(data_val, ep)

    def get_adj(self):
        return self.adj

    def create_adj(self, params):
        """ Returns the adjacency matrix
        Returns:
            adj: the adjacency matrix of the dataset.
        """
        dist_mtx = self.dist_mtx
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
            new[np.arange(dist_mtx.shape[0]), np.arange(dist_mtx.shape[0])] = 0

            # Normalize largest eigenvalue to 1
            eig, _ = np.linalg.eigh(new)
            new = new / eig.max()

        elif params['type'] == 'knn':
            num_nodes = dist_mtx.shape[0]
            for i in range(num_nodes):
                slice_dist = -1 * dist_mtx[i, :]
                ind = torch.topk(torch.tensor(slice_dist), num_nodes - params['n_neighb'])[1].numpy()
                dist_mtx[i, ind] = 0
            dist_mtx = torch.tensor(dist_mtx)
            for i in range(num_nodes):
                dist_mtx[:, i][dist_mtx[:, i]!=0] = F.softmin(dist_mtx[:, i][dist_mtx[:, i]!=0], dim=0)
            dist_mtx = dist_mtx.numpy()
            new = (dist_mtx + dist_mtx.T) / 2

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
            new[np.arange(dist_mtx.shape[0]), np.arange(dist_mtx.shape[0])] = 1
        return new

    def get_dgl_graph(self):
        """ Returns the DGL graph
        Returns:
            adj: the DGL graph of the dataset.
        """
        A = nx.from_numpy_array(self.adj)
        g = dgl.DGLGraph()
        g.from_networkx(A)

        pairs = g.all_edges('all')
        g.edata['weight'] = torch.zeros((g.number_of_edges(), 1))
        for i in range(len(pairs[2])):
            g.edata['weight'][pairs[2]] = self.adj[pairs[0][i], pairs[1][i]]
        return g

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
            transform=self.transform)
        new.adj = self.adj
        return new

    def __len__(self):
        """ Returns the length of the dataset
        Returns:
            len: the length of the dataset
        """
        return len(self.episode_lst)

    def read(self):
        for ep_id in range(len(self.episode_lst)):
            ep = self.episode_lst[ep_id]
            file_mat = secure_loadmat(self.file_dict[ep])
            x = torch.tensor(file_mat['readings'], dtype=torch.float)
            y = torch.tensor(file_mat['labels'], dtype=torch.long)
            print_progress_bar(ep_id + 1,
                               len(self.episode_lst),
                               prefix='Reading files:\t',
                               suffix='Complete',
                               length=50)
            x_loc = torch.tensor(file_mat['alphax'], dtype=torch.float).item()
            y_loc = torch.tensor(file_mat['alphay'], dtype=torch.float).item()

            if len(y.shape) == 1:
                y = y.unsqueeze(0)
            self.file_dict[ep] = (
                x[:, :-1 * self.invalid_tail: self.subsampling],
                y[:, :-1 * self.invalid_tail: self.subsampling],
                torch.tensor([x_loc, y_loc]),
                torch.tensor(file_mat['speed_CSD'], dtype=torch.float),
                torch.tensor(file_mat['width'], dtype=torch.float)
                )
        self.check_and_pad()
        return self

    def check_and_pad(self):
        lengths = []
        for ep in self.episode_lst:
            # Find the length of all episodes
            lengths.append(self.file_dict[ep][1].shape[1])

        if lengths.count(lengths[0]) == len(lengths):
            # The case when all episodes are the same length
            return
        else:
            max_length = max(lengths)
            for ep in self.episode_lst:
                temp = self.file_dict[ep]
                length_fill = max_length - temp[0].shape[1]

                x_fill = np.empty((temp[0].shape[0],length_fill))
                x_fill.fill(np.nan)
                x_fill = torch.tensor(x_fill, dtype=torch.float)

                y_fill = np.empty((temp[1].shape[0],length_fill))
                y_fill.fill(np.nan)
                y_fill = torch.tensor(y_fill, dtype=torch.long)

                self.file_dict[ep] = (
                    torch.cat([temp[0],x_fill], dim=1),
                    torch.cat([temp[1],y_fill], dim=1),
                    temp[2],
                    temp[3],
                    temp[4]
                )

    def __getitem__(self, idx):
        ep_id = self.episode_lst[idx]
        return self.file_dict[ep_id]

    def modify_pred_dataset(self, args, in_place=True):
        new_ep_id = 0
        count_ep = 0
        old_ep_list = self.episode_lst
        old_file_dict = self.file_dict
        D = dict()
        num_windows = 0
        for ep in old_ep_list:
            count_ep += 1
            print_progress_bar(count_ep,
                    len(old_ep_list),
                    prefix='Creating dataset:\t',
                    suffix='Complete',
                    length=50)
            tup = old_file_dict[ep]
            labels = tup[1]
            if args.task == 0:
                if args.overlap_window:
                    for t in range(labels.shape[1] - args.step_feat):
                        x_segment = tup[0][:, t:t+args.step_feat]
                        if np.isnan(x_segment.sum()):
                            # Skip if containing padding units
                            break
                        D[new_ep_id] = (
                            x_segment,
                            labels[:, t+args.step_feat//2]
                        )
                        new_ep_id += 1
                else:
                    t = 0
                    while t < labels.shape[1] - args.step_feat - args.step_ahead:
                        x_segment = tup[0][:, t:t+args.step_feat]
                        if np.isnan(x_segment.sum()):
                            # Skip if containing padding units
                            break
                        num_windows += 1
                        D[new_ep_id] = (
                            x_segment,
                            labels[:, t+args.step_feat//2]
                        )
                        new_ep_id += 1
                        t += args.step_feat
            elif args.task == 1:
                if args.overlap_window:
                    for t in range(labels.shape[1] - args.step_feat):
                        x_segment = tup[0][:, t:t+args.step_feat+args.step_ahead+1]
                        if np.isnan(x_segment.sum()):
                            # Skip if containing padding units
                            break
                        D[new_ep_id] = (
                            x_segment[:, :args.step_feat],
                            labels[:, t+args.step_feat+args.step_ahead]
                        )
                        new_ep_id += 1
                else:
                    t = 0
                    while t < labels.shape[1] - args.step_feat - args.step_ahead:
                        x_segment = tup[0][:, t:t+args.step_feat+args.step_ahead+1]
                        if np.isnan(x_segment.sum()):
                            # Skip if containing padding units
                            break
                        D[new_ep_id] = (
                            x_segment[:, :args.step_feat],
                            labels[:, t+args.step_feat+args.step_ahead]
                        )
                        new_ep_id += 1
                        t += args.step_feat
            else:
                if args.overlap_window:
                    for t in range(labels.shape[1] - args.step_feat):
                        x_segment = tup[0][:, t:t+args.step_feat]
                        if np.isnan(x_segment.sum()):
                            # Skip if containing padding units
                            break
                        D[new_ep_id] = (
                            x_segment,
                            tup[args.task]
                        )
                        new_ep_id += 1
                else:
                    t = 0
                    while t < labels.shape[1] - args.step_feat:
                        x_segment = tup[0][:, t:t+args.step_feat]
                        if np.isnan(x_segment.sum()):
                            # Skip if containing padding units
                            break
                        D[new_ep_id] = (
                            x_segment,
                            tup[args.task]
                        )
                        new_ep_id += 1
                        t += args.step_feat

        if in_place:
            self.file_dict = D
            self.episode_lst = list(range(new_ep_id))
            return self
        else:
            return DatasetCSD(
                episode_lst=list(range(new_ep_id)),
                file_dict=D
            )

def get_dist_mtx(path_dist):
    mtx = secure_loadmat(path_dist)['dist_mtx']
    return mtx
