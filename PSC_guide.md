# PSC Debug Guide

This documentation describes how to use PSC Bridges GPU for running CSD experiments. We assume the reader has GPU allocation for PSC. Please contact Lavender Jiang (yaoj@andrew.cmu.edu) if you have any questions. 


## 1. Create XSEDE account

If you don't have an XSEDE account yet, please create one from the [XSEDE User Portal](https://portal.xsede.org/my-xsede#/guest). 
If you successfully create the account, you should be able to log in and see allocation for CSD project.

![alt text](images/psc_resource.png "resources")

"Bridges GPU AI" is the GPU resources. "Bridges Storage (Pylon)" is the storage resources. The percentage (currently 99%) 
shows how much computational resources we have left.

## 2. Connect to PSC

Use your PSC username (note: your PSC username is different than your XSEDE username) to ssh. If you don't know your 
PSC username, you can check from the XSEDE User Portal.

![alt text](images/username.png "resources")

The command for ssh is (replace USERNAME with your username)
```
ssh USERNAME@bridges.psc.xsede.org
```

Once you successfully log in, you should see this:

![alt text](images/login.png "login")


## 3. Storage on PSC

You should not store anything large in the root directory. Our storage space (pylon) is located at ```$SCRATCH```. 

To go to the storage space, use the command
```cd $SCRATCH```

From here, you can clone our Github repository.

## 4. Running Interactive Jobs

To run jobs on PSC, we need to request computation resource. Our requests would be queued, and the system
would give us access when the requested resource becomes available. 

For debugging, we usually request a 1-hour interactive session to correct any errors in codes. 
Once the code is bug-free, we can then submit jobs using scripts. 

The command for interactive session is
```
interact -p GPU-AI --gres=gpu:volta16:1
```

To request more computational resources, you can also use
```
interact -p GPU-AI --gres=gpu:volta32:4
```

Here ```--gres``` specifies what type of GPU we want. When we use ```--gres=gpu:volta16:1```, we are requesting 1 
Volta16 GPU. When we use ```--gres=gpu:volta32:4```, we are requesting 4 Volta32 GPU. For more details,
see [Bridges Partitions](https://portal.xsede.org/psc-bridges#running:partitions).

After the request, we need to wait for the allocation:

![alt text](images/wait.png "wait")

Once your job is dequeued, you can start running the code like you normally do. For guidance on running codes 
from this repository, see [README](README.md).

## 5. Running Scripted Jobs

Once we make sure our code is bug free from interactive session, we can run long jobs using the ```sbatch``` command.
Here's an example script you can run using sbatch:

```
#!/bin/bash
​
#SBATCH -p GPU-AI
#SBATCH -t 48:00:00
#SBATCH --gres=gpu:p100:2
#SBATCH --mail-type=ALL
#SBATCH --mail-user=USERNAME
​
# First python call the download_dataset.py before running
# Each command will take about 45~50 hours to run.
​
source ~/.bashrc
conda activate CSD
​
python main_lightning.py --extractor_type resnet \
                    --resnet_type 34        \
                    --dataset_dir_name full_training_mixed_dataset_EEG_elec_64     \
                    --test_dataset generic_perf_mixed_dataset_EEG_elec_64   \
                    --val_dataset generic_val_mixed_dataset_EEG_elec_64 \
                    --task 4    \
                    --transform  standard,normal \
                    --support_size 40   \
                    --gpus 2    \
                    --nodes 1   \
                    --batch_size 50  \
                    --dataset_size 100
​
exit
```
Suppose this script has name ```myjob.sh```, then we can submit the job using
```
sbatch myjob.sh
```
Then we would request 2 p100 GPUs for 48 hours. And the results would be sent to USERNAME's email.



