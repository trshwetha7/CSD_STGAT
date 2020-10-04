import pytorch_lightning as pl
from modules.nets.sep_nets import end2end_single_task
from modules.parse_args import parse_main
from modules.utils import get_loaders

datasets, args, DGL_g, weight_balancing = parse_main()
train_loader, test_loader, val_loader = get_loaders(args, datasets)

model = end2end_single_task(
                    DGL_g,
                    args,
                    weight_balancing,
                    train_loader,
                    val_loader
                    )

trainer = pl.Trainer(args)
trainer.fit(model,
            train_dataloader=train_loader,
            val_dataloaders=val_loader
            )
trainer.test(test_dataloader=test_loader)
