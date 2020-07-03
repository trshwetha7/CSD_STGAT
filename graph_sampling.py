

class GraphSampler(object):
    """ Graph sampler object will sample the neighborhood of all nodes in a batch of episodes.
        It will store the graphs and their GFT
    """
    def __init__(self, dataloader, k, use_gft):





def sampled_GFT(loader, x):

    _, GFTinv = np.linalg.eigh(self.adj)
    GFT = np.linalg.inv(GFTinv)
    data = get_data_mtx(self)
    GFT = stack_batch_graph(data,GFT)

    GFT_real = torch.from_numpy(GFT.real.copy()).to(device)
    GFT_imagine = torch.from_numpy(GFT.imag.copy()).to(device)

    dim_3 = data.shape[2]
    data = torch.tensor(data).expand(data.shape[0],data.shape[1],data.shape[2],2)
    data = data.to(device)
    for dim in range(dim_3):
        data[:,:,dim,0] = torch.matmul(GFT_real , data[:,:,dim,0])
        data[:,:,dim,1] = torch.matmul(GFT_imagine , data[:,:,dim,1])

    set_data_mtx(self, data.cpu().numpy())