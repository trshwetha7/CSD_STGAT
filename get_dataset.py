import numpy as np 
path = '/afs/ece.cmu.edu/usr/xujinl/CSD'

"""
The dataset is composed of x and y. The x is a matrix of size [num_node_per_graph x num_graphs, sequence_len, 1],
and y is a matrix of size [num_node_per_graph x num_graphs, sequence_len, 1]. Each value is a double.
"""