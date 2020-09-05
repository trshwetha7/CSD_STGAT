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
from numpy.linalg import norm
from modules.neighborhood_sampling import GraphSampler
from modules.utils import print_progress_bar, stack_batch_graph
from modules.render_CSD import VisualizerCSD
from scipy.io import loadmat


url = 'https://cmu.box.com/shared/static/lpccngwqvqelclvo0l0eh63jj76xoi0p.tar'  # dataset url


class DatasetCSD(Dataset):
    def __init__(
            self,
            episode_lst=[],
            dataset_params={},
            file_dict=None,
            alpha=10,
            transform='',
            max_episodes=-1,
            invalid_tail=0,
            g_params={}):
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
        self.classes = 4
        self.invalid_tail = invalid_tail

        if 'EEG_elec' in dataset_params.keys():
            self.electrode_num = dataset_params['EEG_elec']

        if file_dict is None:
            self.file_dict = {}

            dir_name = dataset_params['dataset_dir']

            if os.path.exists(os.path.join(root_path, dir_name)):
                # First will get a dict of all the files in the specified directory
                for (root, _, filenames) in walk(os.path.join(root_path, dir_name)):
                    for filename in filenames:
                        if 'dist' in filename:
                            dist_mtx = get_dist_mtx(os.path.join(root, filename))
                            self.adj = self.create_adj(dist_mtx, g_params)
                            self.graph_denoiser = GraphDenoiser(self.adj, alpha)
                        elif 'meta' in filename:
                            self.file_dict['meta'] = os.path.join(
                                        root, filename)
                        else:
                            try:
                                ep_id = int(filename.split('_')[0])
                            except:
                                raise ValueError('Unrecogonized file '+filename)
                            if ep_id in self.episode_lst:
                                if 'reading' in filename:
                                    self.file_dict[str(ep_id)+'x'] = os.path.join(
                                        root, filename)
                                elif 'label' in filename:
                                    self.file_dict[str(ep_id)+'y'] = os.path.join(
                                        root, filename)


            # If list is empty, will download dataset.
            if len(self.file_dict) == 0:
                # If the required files are not present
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

                # Init call again
                self.__init__(
                    episode_lst=episode_lst,
                    file_dict=None,
                    alpha=alpha,
                    transform=transform,
                    max_episodes=max_episodes,
                    invalid_tail=invalid_tail,
                    g_params=g_params,
                    dataset_params=dataset_params)
                return

            self.read()

        else:
            self.episode_lst = list(file_dict.keys())
            self.file_dict = file_dict
    
    def get_feature_mtx(self):
        data = []
        for ep in self.episode_lst:
            data.append(self.file_dict[ep][0])
        data = torch.cat(data, dim=0).numpy()
        return data

    def get_label_mtx(self):
        label = []
        for ep in self.episode_lst:
            label.append(self.file_dict[ep][1])
        label = torch.cat(label, dim=0).numpy()
        return label

    def set_label_mtx(self, label):
        N = self.electrode_num
        for i in range(len(self.episode_lst)):
            temp = self.file_dict[self.episode_lst[i]]
            self.file_dict[self.episode_lst[i]] = (
                self.file_dict[self.episode_lst[i]][0], torch.from_numpy(label[i * N:(i + 1) * N, :]),
                temp[2],
                temp[3],
                temp[4],
                temp[5],
                temp[6],
                temp[7]
                )

    def set_feature_mtx(self, feature):
        N = self.electrode_num
        if len(feature.shape) == 3:
            for i in range(len(self.episode_lst)):
                temp = self.file_dict[self.episode_lst[i]]
                self.file_dict[self.episode_lst[i]] = (torch.from_numpy(
                    feature[i * N:(i + 1) * N, :, :]).float(), self.file_dict[self.episode_lst[i]][1],
                    temp[2],
                    temp[3],
                    temp[4],
                    temp[5],
                    temp[6],
                    temp[7])
        else:
            for i in range(len(self.episode_lst)):
                temp = self.file_dict[self.episode_lst[i]]
                self.file_dict[self.episode_lst[i]] = (torch.from_numpy(
                    feature[i * N:(i + 1) * N, :, :, :]).float(), self.file_dict[self.episode_lst[i]][1],
                    temp[2],
                    temp[3],
                    temp[4],
                    temp[5],
                    temp[6],
                    temp[7])

    def transform_neighb_sample(self,  g_s, params, device):
        """
        """
        data = self.get_feature_mtx()
        new_data = g_s.batch_neighb_feat(data, params['aggre'], device)
        self.set_feature_mtx(new_data)

    def fit_neighb_sample(self, params):
        g_s = GraphSampler(self, params['top_eig'], params['neighb_size'], params['neighb_GFT'])
        return g_s

    def transform_dataset(self, test_set, val_set):
        """ Transform the datasets using
            statistics of training set
        """
        # First construct the data matrix
        data_train = self.get_feature_mtx()
        data_val = val_set.get_feature_mtx()
        data_test = test_set.get_feature_mtx()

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

        self.set_feature_mtx(data_train)
        test_set.set_feature_mtx(data_test)
        val_set.set_feature_mtx(data_val)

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
            new[np.arange(self.electrode_num), np.arange(self.electrode_num)] = 0

            # Normalize largest eigenvalue to 1
            eig, _ = np.linalg.eigh(new)
            new = new / eig.max()

        elif params['type'] == 'inverse_exponent':
            pass

        elif params['type'] == 'knn':
            num_nodes = dist_mtx.shape[0]
            for i in range(num_nodes):
                slice_dist = -1 * dist_mtx[i, :]
                ind = torch.topk(torch.tensor(slice_dist), num_nodes - params['n_neighb'])[1].numpy()
                dist_mtx[i, ind] = 0
            dist_mtx = torch.nn.functional.softmin(torch.tensor(dist_mtx), dim=0).numpy()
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
            new[np.arange(self.electrode_num), np.arange(self.electrode_num)] = 1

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

    def get_dgl_graph(self, device):
        """ Returns the DGL graph
        Returns:
            adj: the DGL graph of the dataset.
        """
        A = nx.from_numpy_array(self.adj)
        g = dgl.DGLGraph(A)

        # print(g.number_of_nodes())
        # print(g.number_of_edges())
        # print(g.number_of_edges() / (g.number_of_nodes() * g.number_of_nodes()))
        # exit(0)

        g = g.to(device)
        pairs = g.all_edges('all')
        g.edata['weight'] = torch.zeros((g.number_of_edges(), 1), device=device)
        for i in range(len(pairs[2])):
            g.edata['weight'][pairs[2]] = self.adj[pairs[0][i], pairs[1][i]]
        return g

    def shrink_class(self, classes):
        """ Shrinks the classes into 2 or 3
        Args:
            classes: The target class number to shrink to. If 3,
                will shrink class 3 into class 2. If 2, will shrink 2 and 3
                into 1.
        """
        self.classes = classes
        labels = self.get_label_mtx()
        labels[labels == 3] = 1
        if classes == 2:
            labels[labels == 2] = 1
        self.set_label_mtx(labels)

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
        new.electrode_num = self.electrode_num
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
        return len(self.episode_lst)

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
        if args.v_shuffle:
            dataset.vertical_shuffle()
        if args.use_neighb_sampling:
            assert not args.v_shuffle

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

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        DGL_g = dataset.get_dgl_graph(device)
        g = dataset.get_adj()
        V = VisualizerCSD()

        return in_feat, classes, mult, weight_balancing, DGL_g, g, V

    def read(self):
        print_progress_bar(0,
                           len(self.episode_lst),
                           prefix='\nReading files:\t',
                           suffix='Complete',
                           length=50)
        meta = torch.tensor(loadmat(self.file_dict['meta'])['temp'])
        for ep in self.episode_lst:
            x = torch.tensor(loadmat(self.file_dict[str(ep)+'x'])['temp'])
            y = torch.tensor(loadmat(self.file_dict[str(ep)+'y'])['temp'], dtype=torch.long)
            print_progress_bar(ep + 1,
                               len(self.episode_lst),
                               prefix='Reading files:\t',
                               suffix='Complete',
                               length=50)
            self.file_dict[ep] = (
                x[:, :-1 * self.invalid_tail].unsqueeze(2).unsqueeze(2), 
                y[:, :-1 * self.invalid_tail],
                meta[ep, 0],
                meta[ep, 1],
                meta[ep, 2],
                meta[ep, 3],
                meta[ep, 4],
                meta[ep, 5]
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
                x_fill = torch.tensor(x_fill).unsqueeze(2).unsqueeze(2)

                y_fill = np.empty((temp[0].shape[0],length_fill))
                y_fill.fill(np.nan)
                y_fill = torch.tensor(y_fill, dtype=torch.long)

                self.file_dict[ep] = (
                    torch.cat([temp[0],x_fill], dim=1),
                    torch.cat([temp[1],y_fill], dim=1),
                    temp[2],
                    temp[3],
                    temp[4],
                    temp[5],
                    temp[6],
                    temp[7]
                )

    def append_diff_feat(self):
        """ Append 1st, 2nd difference as features
        """
        degs = [1, 2]
        for ep in self.episode_lst:
            diffs = []
            x, y, temp1, temp2, temp3, temp4, temp5, temp6 = self.file_dict[ep]
            new_x = x.squeeze(2).squeeze(2).numpy()
            for deg in degs:
                diff_new = np.diff(new_x, deg)
                diffs.append(np.expand_dims(np.concatenate(
                    [diff_new, np.zeros((self.electrode_num, deg))], axis=1), 2))
                # Pad zeros at the end
            new_x = np.expand_dims(new_x, 2)
            new_x = np.concatenate([new_x, *diffs], axis=2)
            new_x = torch.tensor(new_x)
            new_x = new_x.unsqueeze(3)
            self.file_dict[ep] = (new_x, y, temp1, temp2, temp3, temp4, temp5, temp6)

    def vertical_shuffle(self):
        """Vertically shuffles the dataset. Destroys the neighbor relationship (adjacency matrix has wrong index).
           Used for approaches that do not use graph for shuffling samples
        """
        # Collect all the data in a tensor and shuffle all rows
        total_x = self.get_feature_mtx()
        total_y = self.get_label_mtx()

        perm = torch.randperm(total_x.shape[0])
        self.perm = perm

        total_x = total_x[perm, :, :]
        total_y = total_y[perm, :]

        self.set_feature_mtx(total_x)
        self.set_label_mtx(total_y)

    def restore_v_shuffle(self):
        # Collect all the data in a tensor and reverse shuffle all rows
        total_x = self.get_feature_mtx()
        total_y = self.get_label_mtx()

        perm = self.perm
        new_x = torch.zeros(total_x.shape)
        new_y = torch.zeros(total_y.shape)
        for i in range(len(self.perm)):
            new_x[i, :, :] = total_x[perm[i], :, :, :]
            new_y[i, :] = total_y[perm[i], :]

        self.set_feature_mtx(new_x)
        self.set_label_mtx(new_y)

    def __getitem__(self, idx):
        ep_id = self.episode_lst[idx]
        tup = self.file_dict[ep_id]
        return {'x': tup[0],
                'y': tup[1],
                'alphax': tup[2],
                'alphay': tup[3],
                'speed': tup[4],
                'width': tup[5],
                'noise_perc': tup[6],
                'subject': tup[7]
                }

    def modify_pred_dataset(self, args, sensor_locs=None):
        new_ep_id = 0
        old_ep_list = self.episode_lst
        old_file_dict = self.file_dict.copy()
        if args.end_to_end == 1 or args.end_to_end == 2:
            for ep in old_ep_list:
                tup = old_file_dict[ep]
                labels = tup[1]
                for t in range(labels.shape[1] - args.step_feat):
                    x_segment = tup[0][:, t:t+args.step_feat, :]
                    if np.isnan(x_segment.sum()):
                        # Skip if containing padding units
                        continue
                    self.file_dict[new_ep_id] = (
                        x_segment,
                        labels[:, t+args.step_feat],
                        tup[2],
                        tup[3],
                        tup[4],
                        tup[5],
                        tup[6],
                        tup[7]
                    )
                    new_ep_id += 1
        else:
            # Normalize tup[2], tup[3], tup[4], tup[5] to the range of [1,0]
            for ep in old_ep_list:
                tup = old_file_dict[ep]
                labels = tup[1]
                for t in range(labels.shape[1] - args.step_feat):
                    label_segment = labels[:, t:t+args.step_feat]
                    if np.isnan(label_segment.sum()):
                        # Skip if containing padding units
                        continue
                    self.file_dict[new_ep_id] = (
                        label_segment,
                        labels[:, t+args.step_feat],
                        tup[2],
                        tup[3],
                        tup[4],
                        tup[5],
                        tup[6],
                        tup[7]
                    )
                    new_ep_id += 1
        self.episode_lst = list(range(new_ep_id))
        if args.normalize_params:
            # Create a matrix of numbers
            mtx_temp = []
            for ep in self.episode_lst:
                tup = self.file_dict[ep]
                mtx_temp.append( torch.tensor( [tup[2], tup[3], tup[4], tup[5]] ).reshape((1,4)) )

            mtx_params = torch.cat(mtx_temp, dim=0)

            # Create the min max scaler and scale the parameters to 0-1 range
            T = sklearn.preprocessing.MinMaxScaler()
            mtx_params = T.fit_transform(mtx_params)

            # Put back the new modified parameters
            for ep in self.episode_lst:
                tup = self.file_dict[ep]
                self.file_dict[ep] = (
                    tup[0],
                    tup[1],
                    mtx_params[ep, 0],
                    mtx_params[ep, 1],
                    mtx_params[ep, 2],
                    mtx_params[ep, 3],
                    tup[6],
                    tup[7]
                )

            if sensor_locs!=None:
                T = sklearn.preprocessing.MinMaxScaler()
                sensor_locs = T.fit_transform(sensor_locs)
        return sensor_locs
        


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


def get_dist_mtx(path_dist):
    mtx = loadmat(path_dist)['dist_mtx']
    return mtx
