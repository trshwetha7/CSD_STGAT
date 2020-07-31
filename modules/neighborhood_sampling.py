import numpy as np
import torch
import copy
from modules.utils import print_progress_bar


class GraphSampler(object):
    """ Graph sampler object will sample the neighborhood of all nodes in a
        batch of episodes. It will store the graphs and their GFT's if
        requested.
    """
    def __init__(self, dataset, top_eig=4, k=2, use_gft=True):
        """ The initialize call for graph sampler object.
            Args:
                loader: The dataloader being used.
                top_eig: When getting the features, will use this number
                of top eigenvalue corresponding graph spectra as new feature
                k: The degree of neighbor being sampled. k=1 will always
                create star graphs.
                use_gft: A boolean variable for whether the gft of each
                sampled subgraph will be computed.
        """
        if k == 2:
            assert top_eig <= 8  # Minimum graph size of 8

        self.k = k
        self.use_gft = use_gft
        self.top_eig = top_eig
        self.neighbs = []
        self.gfts = []
        self.eig_vals = []
        self.graphs = []
        self.adj = dataset.get_adj()
        self.adj_dgl = dataset.get_dgl_graph()
        self.nodes = dataset.electrode_num

        self.sample_graph()
        if use_gft:
            self.find_gft()
        else:
            self.find_graphs()

    def find_gft(self):
        for g in self.neighbs:
            graph = self.adj[g, :]
            graph = graph[:, g]
            eig_val, GFTinv = np.linalg.eigh(graph)
            GFT = np.linalg.inv(GFTinv)
            # TODO: Order eigen-values by total variation
            self.gfts.append(GFT)
            self.eig_vals.append(eig_val)

    def find_graphs(self):
        for g in self.neighbs:
            graph = self.adj[g, :]
            graph = graph[:, g]
            self.graphs.append(graph)

    def sample_neighbors(self, id):
        neighbs = set([id])
        neighbs_res = set()
        for deg in range(self.k):
            for origin in neighbs:
                successors_lst = self.adj_dgl.successors(origin).tolist()
                neighbs_res.update(successors_lst)
            neighbs = copy.copy(neighbs_res)
        return list(neighbs_res)

    def sample_graph(self):
        for node_id in range(self.nodes):
            self.neighbs.append(self.sample_neighbors(node_id))

    def stats_graphs(self):
        Ma = 0
        Mi = np.inf
        for i in range(self.nodes):
            siz = len(self.neighbs[i])
            print(i, "th graph size: ", siz)
            print(self.eig_vals[i])
            if siz < Mi:
                Mi = siz
            if siz > Ma:
                Ma = siz
        print('Max is: ', Ma)
        print('Min is: ', Mi)

    def get_neighb_feat(self, id, x, aggre, device):
        """ Method to get the computed new features from neighborhood
            sampling. If use_gft was True, then the output
            will be the graph spectra of the neighborhood.
            Args:
                id: The feature of which node to be retrieved.
                x: The data for the episode, used to calculate the
                    neighborhood feature. Shape: [u * electrode_num, T, Feats, 1], where
                     u is arbitrary integer
                aggre: The method to aggregate. One of 'top_eig',
                     'mean', 'stepwise_min', 'stepwise_max', 'sum_max', 'sum_min'.
            Returns:
                feat_new:
                A. if aggre is 'top_eig',
                    1. if use_gft is True: The new feature.
                    Shape: [T, Feats x top_eig, 2], with the last dimension for
                    real and imaginary part of the GFTx signal
                    2. if use_gft is False: The new feature.
                    Shape: [T, Feats x top_eig, 1]
                B. if aggre anything else,
                    1. if use_gft is True: The new feature.
                    Shape: [T, Feats, 2], with the last dimension for
                    real and imaginary part of the GFTx signal
                    2. if use_gft is False: The new feature.
                    Shape: [T, Feats, 1]
        """
        if self.use_gft:
            ind = self.neighbs[id]
            x_slice = x[ind, :, :, :]
            x_slice = torch.from_numpy(x_slice).to(device)

            # Separate the real and complex part of GFT and find GFTx
            GFT = self.gfts[id]
            GFT_real = torch.tensor(GFT.real.copy(), device=device).float()
            GFT_imag = torch.tensor(GFT.imag.copy(), device=device).float()
            x_real, x_imag = [], []
            for feat in range(x.shape[2]):
                x_real_temp = torch.matmul(GFT_real, x_slice[:, :, feat, 0])
                x_imag_temp = torch.matmul(GFT_imag, x_slice[:, :, feat, 0])

                if aggre == 'top_eig':
                    x_real_temp = x_real_temp[-1 * self.top_eig:, :]
                    x_imag_temp = x_imag_temp[-1 * self.top_eig:, :]
                elif aggre == 'mean':
                    x_real_temp = torch.mean(x_real_temp, dim=0, keepdim=True)
                    x_imag_temp = torch.mean(x_imag_temp, dim=0, keepdim=True)
                else:
                    combined = x_real_temp.cpu().numpy() + 1j * x_imag_temp.cpu().numpy()
                    # Find the complex matrix and look for max/min graph frequency
                    if aggre == 'stepwise_max':
                        ind = np.argmax(combined, axis=0)
                        x_real_temp = x_real_temp[ind, np.arange(x_real_temp.shape[1])].unsqueeze(0)
                        x_imag_temp = x_imag_temp[ind, np.arange(x_imag_temp.shape[1])].unsqueeze(0)
                    elif aggre == 'stepwise_min':
                        ind = np.argmin(combined, axis=0)
                        x_real_temp = x_real_temp[ind, np.arange(x_real_temp.shape[1])].unsqueeze(0)
                        x_imag_temp = x_imag_temp[ind, np.arange(x_imag_temp.shape[1])].unsqueeze(0)
                    elif aggre == 'sum_max':
                        ind = np.sum(combined, axis=1).argmax()
                        x_real_temp = x_real_temp[ind, :].unsqueeze(0)
                        x_imag_temp = x_imag_temp[ind, :].unsqueeze(0)
                    elif aggre == 'sum_min':
                        ind = np.sum(combined, axis=1).argmax()
                        x_real_temp = x_real_temp[ind, :].unsqueeze(0)
                        x_imag_temp = x_imag_temp[ind, :].unsqueeze(0)

                x_real_temp = torch.transpose(x_real_temp, 0, 1)
                x_imag_temp = torch.transpose(x_imag_temp, 0, 1)

                if x.shape[2] != 1:
                    x_real.append(x_real_temp)
                    x_imag.append(x_imag_temp)
                else:
                    x_real = x_real_temp.unsqueeze(2)
                    x_imag = x_imag_temp.unsqueeze(2)

            if x.shape[2] != 1:
                x_real = torch.cat(x_real, dim=1).unsqueeze(2)
                x_imag = torch.cat(x_imag, dim=1).unsqueeze(2)
            
            return torch.cat([x_real, x_imag], dim=2)

        else:
            # Slice the input
            ind = self.neighbs[id][-1 * self.top_eig:]
            x_slice = x[ind, :, :, :]
            x_slice = x_slice.transpose(0, 1)
            return x_slice.reshape(-1, self.top_eig * x.shape[2], x.shape[3])

    def batch_neighb_feat(self, x, aggre, device):
        """ Takes the data matrix of a dataset and converts to the top
            eigen-value feature version based on the graph structure.
            Args:
                x: The batched data matrix.
                    Shape [B x 340, time steps, features, 1]
                device: The device on which calculation is done
            Returns:
                res: The new feature calculated based on graph strucrure.
                    Shape [B x 340, time steps, feat x top_eig, 2] if use GFT or
                    [B x 340, time steps, feat x top_eig, 1] if not.
        """
        res = []
        for ep_id in range(x.shape[0] // self.nodes):
            res_bat = []
            for node_id in range(self.nodes):
                print_progress_bar(ep_id*self.nodes+node_id,
                    x.shape[0],
                    prefix='Sampling neighbor features:\t',
                    suffix='ep'+str(ep_id),
                    length=50)
                batch_start_ind = ep_id * self.nodes
                batch_end_ind = batch_start_ind + self.nodes
                sli_bat = range(batch_start_ind, batch_end_ind)
                r = self.get_neighb_feat(node_id, x[sli_bat], aggre, device)
                res_bat.append(r.unsqueeze(0))
            res.append(torch.cat(res_bat, dim=0).cpu().numpy())
        return np.concatenate(res, axis=0)

if __name__ == '__main__':
    # Simple test
    from get_dataset import CSD_dataset
    from torch.utils.data import DataLoader

    dataset = CSD_dataset(episode_lst=[0])
    sampler = GraphSampler(dataset)

    sampler.stats_graphs()
