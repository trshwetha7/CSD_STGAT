import torch
import torch.nn as nn
from torch import tensor
import numpy as np
import torch.nn.functional as F
import time
from torch.optim import Adam
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
import gc
DEBUG = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def k_fold(dataset, folds):
    skf = KFold(folds, shuffle=True, random_state=12345)

    test_indices, train_indices = [], []
    for _, idx in skf.split(torch.zeros(len(dataset))):
        test_indices.append(torch.from_numpy(idx))

    val_indices = [test_indices[i - 1] for i in range(folds)]

    for i in range(folds):
        train_mask = torch.ones(len(dataset), dtype=torch.bool)
        train_mask[test_indices[i]] = 0
        train_mask[val_indices[i]] = 0
        train_indices.append(train_mask.nonzero().view(-1))

    return train_indices, test_indices, val_indices

def cross_validation_with_val_set(dataset, model, folds, epochs, batch_size,
                                  lr, lr_decay_factor, lr_decay_step_size,
                                  node_num_per_graph, sequence_len, window_len, y_type,padding,
                                  weight_decay,pred=False,pred_len=20,predictor=None):

    val_losses, test_accs, durations, train_losses, epoch_fin = [], [], [], [], []
    for fold, (train_idx, test_idx,
               val_idx) in enumerate(zip(*k_fold(dataset, folds))):

        train_dataset = dataset.split(train_idx)
        test_dataset = dataset.split(test_idx)
        val_dataset = dataset.split(val_idx)

        model.to(device).reset_parameters()
        model = model.double()
        optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_start = time.perf_counter()

        epoch_fin = []
        report_period = 10
        patience = 200
        epoch_fin.append(-1)
        state_dict_best = None 
        best_res = (np.inf, 0) #Lowest loss, epochs since lowest loss
        for epoch in range(1, epochs + 1):
            
            # if DEBUG:
            #     for obj in gc.get_objects():
            #         try:
            #             if torch.is_tensor(obj) or (hasattr(obj, 'data') and torch.is_tensor(obj.data)):
            #                 print(type(obj), obj.size())
            #         except:
            #             pass

            train_loss, test_acc, val_loss = train_test_eval(model, train_loader, test_loader, 
                    val_loader, optimizer, node_num_per_graph, sequence_len, window_len, padding,
                    y_type, pred, pred_len, predictor)

            val_losses.append(val_loss)
            train_losses.append(train_loss)
            test_accs.append(test_acc)
            if (epoch-1) % report_period==0:
                print('Report at epoch {}: val loss: {:.5f}; test acc: {:.2%}; train loss: {:.5f}'.format(
                        epoch, val_loss,test_acc,train_loss
                ))
            if val_losses[-1] < best_res[0]:
                #If perform better than before, log the best loss and 
                #keep the state dict.
                state_dict_best = model.state_dict()
                best_res = (val_loss,0)
            else:
                #If early termination requirement is met, will fill NaN's 
                #in the list that contains log for losses.
                if best_res[1] == patience:
                    val_losses[-1*patience:] = patience * [np.nan]
                    train_losses[-1*patience:] = patience * [np.nan]
                    test_accs[-1*patience:] = patience * [np.nan]
                    durations[-1*patience:] = patience * [np.nan]

                    val_losses += (epochs-epoch) * [np.nan]
                    train_losses += (epochs-epoch) * [np.nan]
                    test_accs += (epochs-epoch) * [np.nan]

                    durations += (epochs-epoch) * [np.nan] 
                    model.load_state_dict(state_dict_best)
                    epoch_fin[-1] = epoch - patience
                    print('Finished early.')
                    break 
                    #Early termination with backtrack if validation loss doesn't improve
                best_res = (best_res[0],best_res[1]+1)

            if epoch % lr_decay_step_size == 0:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_decay_factor * param_group['lr']

        if epoch_fin[-1] == -1: 
            if val_losses[-1] > best_res[0]: #Finish while waiting
                waited = best_res[1]
                val_losses[-1*waited:] = waited * [np.nan]
                train_losses[-1*waited:] = waited * [np.nan]
                test_accs[-1*waited:] = waited * [np.nan]
                durations[-1*waited:] = waited * [np.nan]
                model.load_state_dict(state_dict_best)
                epoch_fin[-1] = epoch-waited
                print('Finished while waiting.')
            else:
                print('Finished with more potential.') 
                epoch_fin[-1] = epoch
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_end = time.perf_counter()
        durations.append(t_end - t_start)

    loss, test_acc, duration = tensor(val_losses), tensor(test_accs), tensor(durations)
    loss, test_acc = loss.view(folds, epochs).cpu().numpy(), test_acc.view(folds, epochs).cpu().numpy()
    duration = duration.cpu().numpy()
    
    loss, argmin = np.nanmin(loss,axis=1), np.nanargmin(loss,axis=1)
    test_acc = test_acc[np.arange(folds), argmin]
    loss_mean = np.nanmean(loss)
    test_acc_mean = np.nanmean(test_acc)
    test_acc_std = np.nanstd(test_acc)
    duration_mean = np.nanmean(duration)
    print('Val Loss: {:.4f}, Test Accuracy: {:.3f} ± {:.3f}, Duration: {:.3f}, Finished at epoch {}'.
          format(loss_mean, test_acc_mean, test_acc_std, duration_mean, np.mean(np.asarray(epoch_fin))))

    return loss_mean, test_acc_mean

def train_test_eval(model, train_loader, test_loader, val_loader, optimizer, node_num_per_graph,
                    sequence_len, window_len, padding, y_type, pred, pred_len, predictor):

    """ This function implements the training, testing, and eval of a model.
    Args:
        model: The model to be trained/tested/val-ed. (nn.Module)
        train_loader: The dataloader of training set. (DataLoader)
        test_loader: The dataloader of testing set. (DataLoader)
        val_loader: The dataloader for valiadation set. (DataLoader)
        optimizer: The optimizer for the model. (torch.optim)
        node_num_per_graph: The number of nodes in a graph. (integer)
        sequence_len: The length of a graph. (integer)
        window_len: The length of the sliding window. (integer)
        padding: The type of padding to use. For more details, look up run_windowed_model. (string)
        y_type: The type of task to carry out. (string)
        pred: Wether using prediction task or not. (bool)
        pred_len: Length of prediction. (integer)

    Returns:
        train_loss: Train loss.
        val_loss: Validation loss.
        test_acc: Test accuracy

    """

    if not pred:
        train_loss = train(model, train_loader, optimizer, 
            node_num_per_graph, sequence_len, 
            window_len, padding=padding,y_type=y_type)

        val_loss = eval_loss(model, val_loader, optimizer,
                node_num_per_graph, sequence_len, 
            window_len, padding=padding,y_type=y_type)

        test_acc = eval_acc(model, test_loader, optimizer, 
            node_num_per_graph, sequence_len, 
            window_len, padding=padding,y_type=y_type)
        
    else:
        """
        If predicting the future movement, will first use predictor model to
        create a new dataset, and then use those as the x for classifier/regressor to
        predict the ground truth.
        """

        pass
    
    return train_loss, test_acc, val_loss

def eval_acc( model, loader, optimizer, node_num_per_graph, sequence_len, 
    window_len,padding,y_type ):
    model.eval()
    return run_windowed_model( model,loader,optimizer,node_num_per_graph,sequence_len,
        window_len,padding,y_type )[0]

def eval_loss( model, loader, optimizer, node_num_per_graph, sequence_len, 
    window_len,padding, y_type ):
    model.eval()
    return run_windowed_model( model,loader,optimizer,node_num_per_graph,sequence_len,
        window_len,padding,y_type )[1]

def train( model, loader, optimizer, node_num_per_graph, sequence_len, 
    window_len,padding, y_type ):
    model.train()
    return run_windowed_model( model,loader,optimizer,node_num_per_graph,sequence_len,
        window_len,padding,y_type )[1]

def run_windowed_model( model,loader,opt,node_num_per_graph,sequence_len,
        window_len=100,padding='valid-right',y_type='regression' ):
    """ This function does a single run through the loader. 

    Args:
        model: The model to be trained / evaluated.
        loader: The dataloader to be used for training / evaluation.
        opt: The optimizer for the model. 
        node_num_per_graph: The number of nodes in a graph. (integer)
        sequence_len: The length of all sequences. (integer)
        window_len: The length of the sliding window. (integer)
        padding: the type of padding to deal with invalid positions. (string)
        y_type: The type of task being done. (string)
    
    Returns:
        acc: The accuracy of the whole run through dataloader. When doing regression tasks,
            a fuzzy accurary is used. Delta is an adjustable threshold for fuzzy accuracy.
        loss: The average loss across all batches.

    1. Will train the model if it's in training mode.
    2. Regression task will need the model to predict the exact magnitude undernneath each node, 
        while the classification task will ask the model to simply say yes or no.
    3. Possible values for paddings argument:
        a. 'right': Pad zeros to the end and align the windowing result to the start of the window.
        b. 'left': Pad zeros to the start and align the windowing result to the end of the window.
        c. 'valid-left': Ignore the results that include invalid positions and align result to the left.
        d. 'valid-right': Ignore the results that include invalid positions and align result to the right.
    """
    if y_type == 'regression':
        loss_fun = F.mse_loss
    else:
        loss_fun = F.nll_loss
    if 'valid' in padding:
        res_len = sequence_len - window_len
    else: 
        res_len = sequence_len

    batch_num = 0
    total_loss = 0
    total_elems = 0
    total_correct = 0
    for data in loader: 
        x = data['x']
        x = torch.flatten(x,0,1)
        
        dim = 1 if y_type=='regression' else 2
        res = torch.zeros( x.shape[0], res_len, dim ).to(device).double()

        if padding == 'left':
            x = torch.cat( [x, torch.zeros( node_num_per_graph, window_len-1, 1 )], dim=1 ).to(device)
        elif padding == 'right':
            x = torch.cat( [ torch.zeros( node_num_per_graph, window_len-1, 1 ), x], dim=1 ).to(device)
        else:
            x = x.to(device)

        for time_step in range(res_len):
            torch.cuda.empty_cache()
            out = model(x[:,time_step:time_step+window_len]) 
            #[ batch_size,1 ] for regression;
            #[ batch_size,2 ] for classification
            res[:,time_step,:] = out
            
        if y_type == 'regression':
            y = torch.flatten(data['y_reg'],0,1).to(device)
        else:
            y = torch.flatten(data['y_class'],0,1).to(device)
        
        #If valid padding mode, only keep valid positions
        if padding == 'valid-right':
            y = y[:,window_len:]
        elif padding == 'valid-left':
            y = y[:,:-1*window_len]

        #Train or not train
        if y_type == 'classification':
            res = res.transpose(1,2) #nll loss takes [N,Class,D] input
        else:
            res = res.squeeze(2)
        if model.training:
            loss = loss_fun( res, y, reduction='mean' )
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():
                loss = loss_fun( res, y, reduction='mean' )
        
        #Find the accuracy of the model
        if y_type == 'classification':
            #res will have switched its 1 and 2 axis here
            total_correct += y.eq( res.max(1)[1] ).sum().item()
        else: 
            #Fuzzy accuracy
            delta = 0.01
            total_correct += (torch.abs( res - y ) < delta).sum().item()

        total_elems += y.shape[1] * y.shape[0]
        total_loss += loss.item()
        batch_num += 1
        
        #Manually delete the variables to free memory in GPU
        del x
        del y
        torch.cuda.empty_cache()

    return total_correct / total_elems, total_loss / batch_num
        