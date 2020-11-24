def alter_arg_01(trial, args):
    args = base_alt(trial, args)
    return args

def alter_arg_2(trial, args):
    args = base_alt(trial, args)
    args.alpha = trial.suggest_float('alpha', 0, 1)
    return args

def alter_arg_34(trial, args):
    args = base_alt(trial, args)
    args.support_size = trial.suggest_int('support_size', 40, 100)
    return args

def base_alt(trial, args):
    args.learning_rate = trial.suggest_loguniform('learning_rate', 1e-5, 1e-3)
    args.weight_decay = trial.suggest_loguniform('weight_decay', 5e-4, 1e-2)
    args.layers = trial.suggest_int('layers', 2, 4)
    args.hiddens = trial.suggest_int('hiddens', 400, 700, 32)
    args.net = trial.suggest_categorical('net', ['pna', 'MLP', 'gat']) # Just pna, gat and MLP for now
    if args.net != 'MLP': # MLP doesn't use grpah
        if args.EEG_elec >= 128:
            args.n_neighb = trial.suggest_int('n_neighb', 10, 40)
        else:
            args.n_neighb = trial.suggest_int('n_neighb', 2, 10)
    args.extractor_type = trial.suggest_categorical('extractor', ['MS_resnet','inception']) # excluding resnet for now

    args.log_path = 'runs/elec{}_task{}_archive/elec{}_task{}_trial{}_layer{}_hid{}_lr{:.4f}_net{}_ext{}_wtdc{:.4f}_neigh{}'.format(
        args.EEG_elec, args.task, args.EEG_elec, args.task, trial.number, args.layers, args.hiddens, args.learning_rate, args.net, args.extractor_type, 
        args.weight_decay, args.n_neighb
    )
    args.checkpoint_path = args.log_path + '/checkpoint'
    return args