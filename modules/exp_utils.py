def alter_arg_01(trial, args):
    args.learning_rate = trial.suggest_loguniform('learning_rate', 1e-5, 1000)
    args.layers = trial.suggest_int('layers', 2, 7)
    args.hiddens = trial.suggest_int('hiddens', 16, 512, 4) 
    args.net = trial.suggest_categorical('net', ['pna', 'MLP']) # Just pna and MLP for now
    args.extractor_type = trial.suggest_categorical('extractor', ['MS_resnet','inception']) # excluding resnet for now
    args.weight_decay = trial.suggest_loguniform('weight_decay', 5e-4, 100)
    args.decay_patience = trial.suggest_int('decay_patience', 1, 10)
    args.n_neighb = trial.suggest_int('n_neighb', 2, 10)
    args.log_path = 'runs/elec{}_layer{}_hid{}_lr{:.4f}_net{}_ext{}_wtdc{:.4f}_dcpat{}_neigh{}_trial{}'.format(
        args.EEG_elec, args.layers, args.hiddens, args.learning_rate, args.net, args.extractor_type, 
        args.weight_decay, args.decay_patience, args.n_neighb, trial.number
    )
    args.checkpoint_path = args.log_path + '/checkpoint'
    return args

def alter_arg_2(trial, args):
    return None

def alter_arg_34(trial, args):
    return None
