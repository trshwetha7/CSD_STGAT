import dgl

def stack_batch_graph(x,adj):
    N = adj.number_of_nodes()
    assert x.shape[0] % N == 0

    num_graphs = x.shape[0] // N
    graph_lst = [adj] * num_graphs
    batched_adj = dgl.batch(graph_lst)

    return batched_adj