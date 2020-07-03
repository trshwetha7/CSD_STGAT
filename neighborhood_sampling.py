

class GraphSampler(object):
    """ Graph sampler object will sample the neighborhood of all nodes in a batch of episodes.
        It will store the graphs and their GFT's if requested.
    """
    def __init__(self, loader, k, use_gft):
        """ The initialize call for graph sampler object.
            Args:
                loader: The dataloader being used.
                k: The degree of neighbor being sampled. k=1 will always 
                create star graphs.
                use_gft: A boolean variable for whether the gft of each
                sampled subgraph will be computed.
        """
        self.k = k
        self.use_gft = use_gft
        self.graphs = []
        self.gfts = []
        self.adj = loader.dataset.get_adj() 
        self.adj_dgl = loader.dataset.get_dgl_graph() 

        self.sample_graph()
        if use_gft:
            self.find_gft()

    def find_gft(self):
        pass

    def sample_graph(self):
        pass 
    
    def get_neighborhood_feat(self,batch_id,id,x):
        """ Method to get the computed new features from neighborhood
            sampling. If use_gft was specified to be True, then the output 
            will be the graph spectra of the neighborhood. Input is an episode.
            Args:
                batch_id: e.g. if an episode is 5th in the batch, this should be 4.
                id: The feature of which node to be retrieved.
                x: The data for the episode, used to calculate the neighborhood feature.
        """
        if self.use_gft:
            pass
        else:
            pass