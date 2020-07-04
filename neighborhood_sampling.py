import numpy as np
import torch
import copy


class GraphSampler(object):
    """ Graph sampler object will sample the neighborhood of all nodes in a
        batch of episodes. It will store the graphs and their GFT's if
        requested.
    """
    def __init__(self, loader, top_eig=4, k=2, use_gft=True):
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
        self.adj = loader.dataset.get_adj()
        self.adj_dgl = loader.dataset.get_DGL_graph()
        self.nodes = 340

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

    def get_neighborhood_feat_top_eig(self, batch_id, id, x):
        """ Method to get the computed new features from neighborhood
            sampling. If use_gft was specified to be True, then the output
            will be the graph spectra of the neighborhood. Input is an episode.
            Args:
                batch_id: e.g. if an episode is 5th in the batch, this should
                    be 4.
                id: The feature of which node to be retrieved.
                x: The data for the episode, used to calculate the
                    neighborhood feature. Shape: [u * 340, T, Feats, 2], where
                     u is arbitrary integer
            Returns:
                feat_new: The new feature. Shape: [T, Feats x top_eig, 2]
        """
        if self.use_gft:
            # Slice the input
            ind = batch_id * self.nodes + self.neighbs[id]
            x_slice = x[ind, :, :, :]
            # Separate the real and complex part of GFT and find GFTx
            GFT = self.gfts[i]
            x_real = torch.matmul(torch.tensor(GFT.real.clone()), x_slice)
            x_imag = torch.matmul(torch.tensor(GFT.imag.clone()), x_slice)
            x = 
            return
        else:
            # Slice the input
            ind = batch_id * self.nodes + self.neighbs[id][-1 * self.top_eig:]
            x_slice = x[ind, :, :, :]
            x_slice = x_slice.transpose(0, 1)
            return x_slice.reshape(-1, self.top_eig * x.shape[2], x.shape[3])

if __name__ == '__main__':
    # Simple test
    from get_dataset import CSD_dataset
    from torch.utils.data import DataLoader

    dataset = CSD_dataset(episode_lst=[0])
    loader = DataLoader(dataset)
    sampler = GraphSampler(loader)

    sampler.stats_graphs()
