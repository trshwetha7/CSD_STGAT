import dgl
import scipy
import numpy as np

def stack_batch_graph(x,adj):
    if isinstance(adj, np.ndarray):
        N = adj.shape[0]
    else:
        N = adj.number_of_nodes()
    assert x.shape[0] % N == 0

    num_graphs = x.shape[0] // N
    graph_lst = [adj] * num_graphs
    
    if isinstance(adj, np.ndarray):
        batched_adj = scipy.linalg.block_diag(*graph_lst)
    else:
        batched_adj = dgl.batch(graph_lst)

    return batched_adj
