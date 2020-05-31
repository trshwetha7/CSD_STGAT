import torch
import torch.nn as nn
from torch import tensor
import numpy as np
import torch.nn.functional as F
import time
from torch.optim import Adam
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score 
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
import enum
import random

class paddings(enum.Enum):
    right = 0
    left = 1
    #mid = 2
    valid_left = 3
    valid_right = 4
    valid_mid = 5

valid_paddings = [paddings.valid_left, paddings.valid_right, paddings.valid_mid]
pad_paddings = [paddings.left, paddings.right]

class y_types(enum.Enum):
    regression = 0
    classification = 1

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
                                  weight_decay,shuffle_steps,path,pred=False,pred_len=20,predictor=None):

    val_losses, test_scores, durations, train_scores, epoch_fin = [], [], [], [], []
    writer = SummaryWriter(path) #Writer for logging tensorboard
    for fold, (train_idx, test_idx,
               val_idx) in enumerate(zip(*k_fold(dataset, folds))):

        train_dataset = dataset.split(train_idx)
        test_dataset = dataset.split(test_idx)
        val_dataset = dataset.split(val_idx)

        model.reset_parameters()
        model = model.float()
        optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_start = time.perf_counter()

        epoch_fin = []
        report_period = 10
        patience = 20
        epoch_fin.append(-1)
        state_dict_best = None 
        best_res = (np.inf, 0) #Lowest loss, epochs since lowest loss
        for epoch in range(1, epochs + 1):
            train_F1, test_F1, val_loss = train_test_eval(model, train_loader, test_loader, 
                    val_loader, optimizer, node_num_per_graph, sequence_len, window_len, padding,
                    y_type, pred, pred_len, predictor,shuffle_steps,writer,fold)

            val_losses.append(val_loss)
            train_scores.append(train_F1)
            test_scores.append(test_F1)
            if (epoch-1) % report_period==0:
                print('Report at epoch {}: val loss: {:.5f}; test F1 score: {:.2%}; train F1 score: {:.2%}'.format(
                        epoch, val_loss,test_F1,train_F1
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
                    train_scores[-1*patience:] = patience * [np.nan]
                    test_scores[-1*patience:] = patience * [np.nan]
                    durations[-1*patience:] = patience * [np.nan]

                    val_losses += (epochs-epoch) * [np.nan]
                    train_scores += (epochs-epoch) * [np.nan]
                    test_scores += (epochs-epoch) * [np.nan]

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
                train_scores[-1*waited:] = waited * [np.nan]
                test_scores[-1*waited:] = waited * [np.nan]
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

    loss, test_acc, duration = tensor(val_losses), tensor(test_scores), tensor(durations)
    loss, test_acc = loss.view(folds, epochs).cpu().numpy(), test_acc.view(folds, epochs).cpu().numpy()
    duration = duration.cpu().numpy()
    
    loss, argmin = np.nanmin(loss,axis=1), np.nanargmin(loss,axis=1)
    test_acc = test_acc[np.arange(folds), argmin]
    loss_mean = np.nanmean(loss)
    test_acc_mean = np.nanmean(test_acc)
    test_acc_std = np.nanstd(test_acc)
    duration_mean = np.nanmean(duration)
    print('Val Loss: {:.4f}, Test F1 score: {:.3f} ± {:.3f}, Duration: {:.3f}, Finished at epoch {}'.
          format(loss_mean, test_acc_mean, test_acc_std, duration_mean, np.mean(np.asarray(epoch_fin))))

    return loss_mean, test_acc_mean

def train_test_eval(model, train_loader, test_loader, val_loader, optimizer, node_num_per_graph,
                    sequence_len, window_len, padding, y_type, pred, pred_len, predictor,shuffle_steps,
                    writer,fold):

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
        padding: The type of padding to use. For more details, look up run_windowed_model. (enum)
        y_type: The type of task to carry out. (enum)
        pred: Wether using prediction task or not. (bool)
        pred_len: Length of prediction. (integer)
        writer: The tensorboardX summary writer. 

    Returns:
        train_loss: Train loss.
        val_loss: Validation loss.
        test_acc: Test accuracy

    """

    train_acc, train_loss = train(model, train_loader, optimizer, 
        node_num_per_graph, sequence_len, 
        window_len,padding=padding,y_type=y_type, shuffle_steps=shuffle_steps)

    val_acc, val_loss = eval_loss(model, val_loader, optimizer,
            node_num_per_graph, sequence_len, 
        window_len,padding=padding,y_type=y_type, shuffle_steps=shuffle_steps)

    test_acc, test_loss = eval_acc(model, test_loader, optimizer, 
        node_num_per_graph, sequence_len, 
        window_len,padding=padding,y_type=y_type, shuffle_steps=shuffle_steps)

    writer.add_scalar( 'train/fold_'+str(fold)+'/loss', train_loss )
    writer.add_scalar( 'train/fold_'+str(fold)+'/acc', train_acc )
    writer.add_scalar( 'test/fold_'+str(fold)+'/loss', test_loss )
    writer.add_scalar( 'test/fold_'+str(fold)+'/acc', test_acc )
    writer.add_scalar( 'validation/fold_'+str(fold)+'/loss', val_loss )
    writer.add_scalar( 'validation/fold_'+str(fold)+'/acc', val_acc )
    
    return train_acc, test_acc, val_loss

def eval_acc( model, loader, optimizer, node_num_per_graph, sequence_len, 
    window_len,padding,y_type,shuffle_steps ):
    model.eval()
    return run_windowed_model( model,loader,optimizer,node_num_per_graph,sequence_len,
        window_len,padding,y_type,shuffle_steps )

def eval_loss( model, loader, optimizer, node_num_per_graph, sequence_len, 
    window_len,padding, y_type,shuffle_steps ):
    model.eval()
    return run_windowed_model( model,loader,optimizer,node_num_per_graph,sequence_len,
        window_len,padding,y_type,shuffle_steps )

def train( model, loader, optimizer, node_num_per_graph, sequence_len, 
    window_len,padding, y_type, shuffle_steps ):
    model.train()
    return run_windowed_model( model,loader,optimizer,node_num_per_graph,sequence_len,
        window_len,padding,y_type,shuffle_steps )

def run_windowed_model( model,loader,opt,node_num_per_graph,sequence_len,
        window_len=100,padding=paddings.valid_left,y_type=y_types.regression,shuffle_steps=False ):
    """ This function does a single run through the loader. 

    Args:
        model: The model to be trained / evaluated.
        loader: The dataloader to be used for training / evaluation.
        opt: The optimizer for the model. 
        node_num_per_graph: The number of nodes in a graph. (integer)
        sequence_len: The length of all sequences. (integer)
        window_len: The length of the sliding window. (integer)
        padding: the type of padding to deal with invalid positions. (enum)
        y_type: The type of task being done. (enum)
    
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
        c. 'valid_left': Ignore the results that include invalid positions and align result to the left.
        d. 'valid_right': Ignore the results that include invalid positions and align result to the right.
        e. 'valid_mid': Ignore the results that include invalid positions and align result to the middle.
    """
    if y_type is y_types.regression:
        loss_fun = F.l1_loss
    else:
        #Imbalanced classification loss
        loss_fun = nn.NLLLoss()

    if padding in valid_paddings:
        if padding is paddings.valid_mid:
            res_len = sequence_len - window_len//2*2
        else:
            res_len = sequence_len - window_len
    else: 
        res_len = sequence_len

    batch_num = 0
    total_loss = 0
    total_elems = 0
    total_F1 = 0
    for data in loader: 
        x = data['x']
        x = torch.flatten(x,0,1)        

        x = x.to(device).float()
        if padding is paddings.left:
            x = torch.cat( [x, torch.zeros( x.shape[0], window_len-1, 1 ,device=device)], dim=1 )
        elif padding is paddings.right:
            x = torch.cat( [ torch.zeros( x.shape[0], window_len-1, 1 ,device=device), x], dim=1 )            
                
        if y_type is y_types.regression:
            y = torch.flatten(data['y_reg'],0,1).to(device)
        else:
            y = torch.flatten(data['y_class'],0,1).to(device)
        
        #If valid padding mode, only keep valid positions
        if padding is paddings.valid_right:
            y = y[:,window_len:]
        elif padding is paddings.valid_left:
            y = y[:,:-1*window_len]
        elif padding is paddings.valid_mid:
            erase = window_len//2
            y = y[:,erase:-1*erase]

        loss = 0
        all_steps = list(range(res_len))
        if shuffle_steps:
            random.shuffle(all_steps)
        for time_step in all_steps:
            opt.zero_grad()
            y_temp = y[:, time_step]
            out = model(x[:, time_step:time_step+window_len]) 
            #[ batch_size,1 ] for regression;
            #[ batch_size,2 ] for classification
            
            if y_type is y_types.regression:
                y_temp = y_temp.unsqueeze(1)
            #Calculate and add loss
            if model.training:    
                loss_temp = loss_fun( out, y_temp )
                loss_temp.backward()
                opt.step()
                loss += loss_temp.detach()
            else:
                with torch.no_grad():
                    loss += loss_fun( out, y_temp ).detach()
            #Find the accuracy of the model
            if y_type is y_types.classification:
                #res will have switched its 1 and 2 axis here
                F1 = f1_score( y_temp.cpu().numpy(),out.max(1)[1].cpu().numpy(),average='micro' )
                total_F1 += F1
                total_elems += 1
            else: 
                #Fuzzy accuracy
                exit(1)

        total_loss += loss.detach()
        batch_num += 1

    return torch.true_divide(total_F1, total_elems), torch.true_divide(total_loss, batch_num)
        