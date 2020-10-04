import pytorch_lightning as pl
from modules.nets.sep_nets import end2end_single_task
from modules.parse_args import parse_main
from modules.utils import get_loaders

datasets, arg_dict = parse_main()
DGL_g = arg_dict['DGL_g']
train_loader, test_loader, val_loader = get_loaders(arg_dict['args'], datasets)

model = end2end_single_task(
                    DGL_g,
                    arg_dict
                    )
trainer = pl.Trainer(arg_dict['args'])
trainer.fit(model,
            train_dataloader=train_loader,
            val_dataloaders=val_loader
            )
trainer.test(test_dataloader=test_loader)
