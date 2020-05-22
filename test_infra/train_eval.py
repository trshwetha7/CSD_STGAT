import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.data.DataLoader as DataLoader

loss_fun = F.nll_loss

def run_windowed_model( model,dataset,opt,node_num_per_graph,sequence_len,batch_size=128,
        window_len=100,padding='right',random_state=123,y_type='regression' ):
    """
    This function does a single run through the dataset. 
    1. Opt is the optimizer.
    2. Will train the model if it's in training mode.
    3. Regression task will need the model to predict the exact magnitude undernneath each node, 
        while the classification task will ask the model to simply say yes or no.
    4. Few ways to deal with empty values in window:
        a. 'right': Pad zeros to the end and align the windowing result to the start of the window.
        b. 'left': Pad zeros to the start and align the windowing result to the end of the window.
        c. 'valid-left': Ignore the results that include invalid positions and align result to the left.
        d. 'valid-right': Ignore the results that include invalid positions and align result to the left.
    """
    if padding == 'left':
        dataset.data.x = torch.cat( [dataset.data.x, torch.zeros( node_num_per_graph, window_len-1, 1 )], dim=1 )
    elif padding == 'right':
        dataset.data.x = torch.cat( [ torch.zeros( node_num_per_graph, window_len-1, 1 ), dataset.data.x], dim=1 )
    if 'valid' in padding:
        res_len = dataset.data.y.shape[1] - window_len
    else: 
        res_len = dataset.data.y.shape[1]

    loader = DataLoader(dataset, batch_size, random_state=random_state)

    batch_num = 0
    total_loss = 0
    all_res = []
    for data in loader:  
        res = torch.zeros( data.x.shape[0], res_len, 1 )
        btch_stt = batch_num*batch_size
        btch_ed = (batch_num+1)*batch_size
        if y_type == 'regression':
            y = data.y_regression
        else:
            y = data.y_classification
        for time_step in range(res_len):
            out = model(data.x[:,time_step:time_step+window_len]) 
            #[ batch_size, window_len ,1 ] for regression
            #[ batch_size, window_len ,2 ] for classification
            res[:,time_step,:] = out  
        all_res.append(res)
        if padding == 'valid-right':
            y = y[btch_stt:btch_ed,window_len:]
        elif padding == 'valid-left':
            y = y[btch_stt:btch_ed,:-1*window_len]
        else:
            y = y[btch_stt:btch_ed,:]
        loss = loss_fun( res, y, reduction='mean' )
        if model.training:
            opt.zero_grad()
            loss.backward()
            opt.step()
        total_loss += loss.item()
        batch_num += 1

    return total_loss / len(loader), torch.cat( all_res, dim=0 )
        
    
    