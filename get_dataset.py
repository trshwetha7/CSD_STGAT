""" download and process dataset
author: Chris Liu
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data.dataset import Dataset
from os import walk
from mat73 import loadmat as loadmat73
import os
import dgl
import copy
import scipy
import sklearn.preprocessing
import networkx as nx
from numpy.linalg import norm
from modules.utils import print_progress_bar, stack_batch_graph, secure_loadmat, load_sensor_loc
import psutil
import gc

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

        root_path = '/ocean/projects/ele240007p/mzhou5/CSD_STGAT_copy/Data/ready_data/' # change later Data/ready_data/
        # root_path = "/jet/home/mzhou5/local_data/ready_data/"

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
                            print("Successfully loaded dist_mtx with shape:", dist_mtx.shape)  # Debug print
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

    def compute_mean_std(self):
        """Compute mean and standard deviation across all episodes in the dataset."""
        all_features = []

        for ep in self.episode_lst:
            data = self.get_feature_mtx(ep)  # Get data
            if data is None or data.nelement() == 0:
                print(f"🚨 Warning: Empty feature matrix for episode {ep}!")
                continue  # Skip empty episodes

            data = data.numpy()  # Convert to NumPy array
            all_features.append(data)

        if len(all_features) == 0:
            raise ValueError("❌ No valid feature matrices found! Dataset is empty.")

        all_features = np.concatenate(all_features, axis=0)  # Stack all features
        mean = np.mean(all_features, axis=0)
        std = np.std(all_features, axis=0) + 1e-8  # Avoid division by zero

        print(f"✅ Computed Mean: {mean[:5]}")  # Print first 5 mean values
        print(f"✅ Computed Std: {std[:5]}")  # Print first 5 std values

        return mean, std
    
    def normalize(self, mean, std):
        """Normalize dataset features using given mean and std."""
        for ep in self.episode_lst:
            data = self.get_feature_mtx(ep)

            if data is None or data.nelement() == 0:
                print(f"🚨 Skipping empty episode {ep} during normalization.")
                continue

            data = data.numpy()  # Convert to NumPy
            normalized_data = (data - mean) / std  # Normalize

            # Debug prints
            print(f"📏 Episode {ep}: First 5 values before normalization: {data[:5]}")
            print(f"📏 Episode {ep}: First 5 values after normalization: {normalized_data[:5]}")

            self.set_feature_mtx(torch.tensor(normalized_data, dtype=torch.float), ep)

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

        # g = dgl.DGLGraph()
        # g.from_networkx(A)
        g = dgl.from_networkx(A)

        pairs = g.all_edges('all')
        g.edata['weight'] = torch.zeros((g.number_of_edges(), 1))
        for i in range(len(pairs[2])):
            g.edata['weight'][i] = self.adj[pairs[0][i], pairs[1][i]]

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

    # def read(self):
    #     sensor_locs = self.get_sensor_locs()
    #     for ep_id in range(len(self.episode_lst)):
    #         ep = self.episode_lst[ep_id]
    #         file_mat = secure_loadmat(self.file_dict[ep])
    #         x = torch.tensor(file_mat['readings'], dtype=torch.float)
    #         y = torch.tensor(file_mat['labels'], dtype=torch.long)
    #         print_progress_bar(ep_id + 1,
    #                            len(self.episode_lst),
    #                            prefix='Reading files:\t',
    #                            suffix='Complete',
    #                            length=50)


    #         # # Monitor memory usage
    #         # if ep_id % 10 == 0:  # Print memory usage every 10 files
    #         #     print(f"Memory Usage: {psutil.virtual_memory().percent}%")
            
    #         if psutil.virtual_memory().percent > 90:  # If memory exceeds 90%, stop loading
    #             print("Memory too high! Stopping dataset loading.")
    #             break
        
    #         x_loc = torch.tensor(file_mat['alphax'], dtype=torch.float).item()
    #         y_loc = torch.tensor(file_mat['alphay'], dtype=torch.float).item()
    #         # electrode = self.coord_to_class(x_loc, y_loc, sensor_locs)
    #         quadrant = self.coord_to_quadrant(x_loc, y_loc)

    #         if len(y.shape) == 1:
    #             y = y.unsqueeze(0)
            
    #         self.file_dict[ep] = (
    #             x[:, :-1 * self.invalid_tail: self.subsampling],
    #             y[:, :-1 * self.invalid_tail: self.subsampling],
    #             # torch.tensor([electrode], dtype=torch.long),
    #             # torch.tensor([x_loc, y_loc]),
    #             torch.tensor([quadrant], dtype=torch.long),
    #             # torch.tensor([x_loc, y_loc, quadrant], dtype=torch.float),
    #             torch.tensor(file_mat['speed_CSD'], dtype=torch.float),
    #             torch.tensor(file_mat['width'], dtype=torch.float),
    #             )

    #     self.check_and_pad()
    #     print('check_and_pad')
    #     return self

    # def read(self):
    #     """Memory-efficient dataset loading with automatic memory cleanup."""
        
    #     sensor_locs = self.get_sensor_locs()

    #     for ep_id, ep in enumerate(self.episode_lst):
    #         print(f"Loading episode {ep_id + 1}/{len(self.episode_lst)}: {ep}")

    #         # Monitor memory before loading
    #         mem_before = psutil.virtual_memory().percent
    #         print(f"Memory Before Loading: {mem_before:.2f}%")
            
    #         file_mat = secure_loadmat(self.file_dict[ep])  # Load file

    #         mem_after = psutil.virtual_memory().percent
    #         print(f"Memory After Loading: {mem_after:.2f}%")

    #         if mem_after > 85:
    #             print("❌ Memory too high! Stopping dataset loading.")
    #             break

    #         x = torch.tensor(file_mat['readings'], dtype=torch.float)
    #         y = torch.tensor(file_mat['labels'], dtype=torch.long)

    #         x_loc = float(file_mat['alphax'])
    #         y_loc = float(file_mat['alphay'])
    #         quadrant = self.coord_to_quadrant(x_loc, y_loc)

    #         if len(y.shape) == 1:
    #             y = y.unsqueeze(0)

    #         # **🚨 Save data to disk instead of keeping everything in RAM**
    #         np.save(f"/jet/home/mzhou5/local_data/cached_{ep}_x.npy", x.numpy())
    #         np.save(f"/jet/home/mzhou5/local_data/cached_{ep}_y.npy", y.numpy())

    #         self.file_dict[ep] = (
    #             f"/jet/home/mzhou5/local_data/cached_{ep}_x.npy",
    #             f"/jet/home/mzhou5/local_data/cached_{ep}_y.npy",
    #             torch.tensor([quadrant], dtype=torch.long),
    #             torch.tensor(file_mat['speed_CSD'], dtype=torch.float),
    #             torch.tensor(file_mat['width'], dtype=torch.float),
    #         )

    #         del x, y, file_mat
    #         torch.cuda.empty_cache()
    #         gc.collect()

    #     print("✅ Dataset loading completed.")
    
    def read(self):
        sensor_locs = self.get_sensor_locs()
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

            # electrode = self.coord_to_class(x_loc, y_loc, sensor_locs)
            quadrant = self.coord_to_quadrant(x_loc, y_loc)

            if len(y.shape) == 1:
                y = y.unsqueeze(0)
            self.file_dict[ep] = (
                x[:, :-1 * self.invalid_tail: self.subsampling],
                y[:, :-1 * self.invalid_tail: self.subsampling],
                # torch.tensor([electrode], dtype=torch.long),
                # torch.tensor([x_loc, y_loc]),
                torch.tensor([quadrant], dtype=torch.long),
                # torch.tensor([x_loc, y_loc, quadrant], dtype=torch.float),
                torch.tensor(file_mat['speed_CSD'], dtype=torch.float),
                torch.tensor(file_mat['width'], dtype=torch.float),
                )
        self.check_and_pad()
        return self
    
    # def read(self):
    #     """Memory-efficient dataset loading with automatic conversion to .npy."""
        
    #     sensor_locs = self.get_sensor_locs()

    #     for ep_id, ep in enumerate(self.episode_lst):
    #         # print(f"📥 Loading episode {ep_id + 1}/{len(self.episode_lst)}: {ep}")

    #         # Monitor memory before loading
    #         mem_before = psutil.virtual_memory().percent
    #         # print(f"💾 Memory Before Loading: {mem_before:.2f}%")
            
    #         file_mat = secure_loadmat(self.file_dict[ep])  # Load .mat file safely

    #         mem_after = psutil.virtual_memory().percent
    #         # print(f"💾 Memory After Loading: {mem_after:.2f}%")

    #         if mem_after > 85:
    #             print("❌ Memory too high! Stopping dataset loading.")
    #             break

    #         # Print progress bar
    #         print_progress_bar(ep_id + 1,
    #                            len(self.episode_lst),
    #                            prefix='Reading files:\t',
    #                            suffix='Complete',
    #                            length=50)

    #         x = torch.tensor(file_mat['readings'], dtype=torch.float)
    #         y = torch.tensor(file_mat['labels'], dtype=torch.long)

    #         x_loc = float(file_mat['alphax'])
    #         y_loc = float(file_mat['alphay'])
    #         quadrant = self.coord_to_quadrant(x_loc, y_loc)

    #         if len(y.shape) == 1:
    #             y = y.unsqueeze(0)

    #         # 🚨 **Convert .mat tensors to .npy for memory efficiency**
    #         np.save(f"/jet/home/mzhou5/local_data/cached_{ep}_x.npy", x.numpy())
    #         np.save(f"/jet/home/mzhou5/local_data/cached_{ep}_y.npy", y.numpy())

    #         self.file_dict[ep] = (
    #             f"/jet/home/mzhou5/local_data/cached_{ep}_x.npy",
    #             f"/jet/home/mzhou5/local_data/cached_{ep}_y.npy",
    #             torch.tensor([quadrant], dtype=torch.long),
    #             torch.tensor(file_mat['speed_CSD'], dtype=torch.float),
    #             torch.tensor(file_mat['width'], dtype=torch.float),
    #         )

    #         # 🚀 Free memory after saving
    #         del x, y, file_mat
    #         torch.cuda.empty_cache()
    #         gc.collect()

    #     print("✅ Dataset loading completed.")


    def rot_to_cartesian(self, alpha_x, alpha_y):
        x_rad = np.deg2rad(alpha_x)
        y_rad = np.deg2rad(alpha_y)

        Rx = np.array([[1, 0, 0],
                          [0, np.cos(x_rad), -np.sin(x_rad)],
                          [0, np.sin(x_rad), np.cos(x_rad)]])
        Ry = np.array([[np.cos(y_rad), 0, np.sin(y_rad)],
                          [0, 1, 0],
                          [-np.sin(y_rad), 0, np.cos(y_rad)]])
        
        R = Rx @ Ry
        initial_point = np.array([0, 0, 78]) # 7.8 cm is the brain radius
        final_point = R @ initial_point

        return final_point



    def coord_to_hemisphere(self, x, y):
        if y > 0:
            return 0 # left hemisphere
        else:
            return 1 # right hemisphere
    
    def coord_to_quadrant(self, x, y):
        if x > 0 and y > 0:
            return 0 # left top
        elif x < 0 and y > 0:
            return 1 # left bottom
        elif x < 0 and y < 0:
            return 2 # right bottom
        else:
            return 3 # right top

    def coord_to_class(self, x, y, sensor_locs):
        x, y = self.scale(x, y)
        def alpha_to_coords(alphax, alphay):
            alphax_rad = np.deg2rad(alphax)
            alphay_rad = np.deg2rad(alphay)
            Rx = np.array([[1, 0, 0],
                           [0, np.cos(alphax_rad), -np.sin(alphax_rad)],
                           [0, np.sin(alphax_rad), np.cos(alphax_rad)]])
            Ry = np.array([[np.cos(alphay_rad), 0, np.sin(alphay_rad)],
                            [0, 1, 0],
                            [-np.sin(alphay_rad), 0, np.cos(alphay_rad)]])
            Rz = np.eye(3)

            rotation_matrix = Rz @ Ry @ Rx
            coords = rotation_matrix @ np.array([0, 0, 1])
            return coords
            
        coord = alpha_to_coords(x, y)
        coord_tensor = torch.tensor(coord[:2])
        distances = torch.sqrt(torch.sum((sensor_locs - coord_tensor) ** 2, dim=1))
        nearest_sensor = torch.argmin(distances)
        return nearest_sensor
    
    def scale(self, x, y):
        sensor_locs = self.get_sensor_locs()

        x_min, x_max = sensor_locs[:, 0].min(), sensor_locs[:, 0].max()
        y_min, y_max = sensor_locs[:, 1].min(), sensor_locs[:, 1].max()

        x_scaled = x * (x_max - x_min) / 80 + (x_max + x_min) / 2
        y_scaled = y * (y_max - y_min) / 80 + (y_max + y_min) / 2

        return x_scaled, y_scaled

    
    def get_sensor_locs(self):
        dist_mtx = self.dist_mtx

        # sensor_locs part
        base_path = 'Data/matlab_data_generation/'
        temp_x = np.zeros((dist_mtx.shape[0], 1))
        temp_y = np.zeros((dist_mtx.shape[0], 1))
        patient_list = [1, 2, 4]
        for patient_id in patient_list:
            temp = loadmat73(base_path+'sensor_locs_alphax_alphay_{}_{}.mat'.format(patient_id, dist_mtx.shape[0]))
            temp_x += np.expand_dims(temp['Alpha_x'], 1)
            temp_y += np.expand_dims(temp['Alpha_y'], 1)

        temp_x = temp_x / len(patient_list)
        temp_y = temp_y / len(patient_list)
        sensor_locs = torch.tensor(np.concatenate([temp_x, temp_y], axis=1))

        return sensor_locs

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

    # def check_and_pad(self):
    #     """Efficiently pads dataset with minimal memory overhead."""

    #     lengths = [np.load(self.file_dict[ep][1]).shape[1] for ep in self.episode_lst]  # Load labels directly

    #     if len(set(lengths)) == 1:
    #         print("✅ All sequences already have the same length. No padding needed.")
    #         return

    #     max_length = max(lengths)
    #     batch_size = 3  # 🚨 Lower batch size for memory safety

    #     print(f"🔹 Padding dataset to max length: {max_length} with batch size: {batch_size}")

    #     for i in range(0, len(self.episode_lst), batch_size):
    #         batch_episodes = self.episode_lst[i:i + batch_size]

    #         # Check memory usage before processing
    #         mem_usage = psutil.virtual_memory().percent
    #         print(f"📊 Memory Before Batch {i//batch_size + 1}: {mem_usage:.2f}%")

    #         if mem_usage > 80:
    #             print("❌ Memory too high! Stopping padding process.")
    #             break

    #         for ep in batch_episodes:
    #             temp_x_path = self.file_dict[ep][0]
    #             temp_y_path = self.file_dict[ep][1]

    #             x = torch.tensor(np.load(temp_x_path), dtype=torch.float)
    #             y = torch.tensor(np.load(temp_y_path), dtype=torch.long)

    #             x_len, y_len = x.shape[1], y.shape[1]

    #             if x_len == max_length and y_len == max_length:
    #                 continue

    #             with torch.no_grad():
    #                 x_padded = torch.zeros((x.shape[0], max_length), dtype=x.dtype)
    #                 y_padded = torch.zeros((y.shape[0], max_length), dtype=y.dtype)

    #                 x_padded[:, :x_len] = x
    #                 y_padded[:, :y_len] = y

    #             # Save new `.npy` files to avoid memory duplication
    #             np.save(temp_x_path, x_padded.numpy())
    #             np.save(temp_y_path, y_padded.numpy())

    #             # Store file paths instead of keeping in RAM
    #             self.file_dict[ep] = (temp_x_path, temp_y_path, self.file_dict[ep][2], self.file_dict[ep][3], self.file_dict[ep][4])

    #             del x, y, x_padded, y_padded
    #             torch.cuda.empty_cache()
    #             gc.collect()

    #         mem_usage_after = psutil.virtual_memory().percent
    #         print(f"📊 Memory After Batch {i//batch_size + 1}: {mem_usage_after:.2f}%")

    #     print("✅ Padding completed successfully.")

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
            # print(f"-------- {count_ep}")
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

# def get_dist_mtx(path_dist):
#     mtx = secure_loadmat(path_dist)['dist_mtx']
#     return mtx

def get_dist_mtx(path_dist):
    import scipy.io

    print(f"Loading distance matrix from: {path_dist}")

    try:
        mat_contents = scipy.io.loadmat(path_dist)
        # print("Keys in .mat file:", mat_contents.keys())  # Ensure `dist_mtx` exists
        if 'dist_mtx' in mat_contents:
            # print("Shape of dist_mtx:", mat_contents['dist_mtx'].shape)
            # print("Sample values:", mat_contents['dist_mtx'][:5, :5])  # Print a small portion
            return mat_contents['dist_mtx']
        else:
            raise ValueError("Key 'dist_mtx' not found in the provided .mat file.")
    except Exception as e:
        print(f"Error loading {path_dist}: {e}")
        raise
