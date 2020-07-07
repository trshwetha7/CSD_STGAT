# How to visualize the training/validation/testing loss and metrics:
When you run the main file, specify the directory to store the logs by using ```--log_path PATH```, and the default path will be "runs/default". Then you can use ```tensorboard --logdir=PATH``` to create the tensorboard session. Rememeber to ssh to where you run tensorboard to access the page locally.

# How to visualize classification/prediction results in comparison with ground truth: