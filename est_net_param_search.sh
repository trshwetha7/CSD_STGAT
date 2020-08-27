# code for automatically running experiments
# for tmux scripting, see https://www.peterdebelak.com/blog/tmux-scripting/
code=main_pred.py
dataset=large_mixed_dataset_EEG_elec_256_Subject_1
dataset_size=300
batch_size=200
EEG_elec=256
epochs=6
hiddens=1024
net=GraphSage
layers=4
joint_in_layer=2

for readout in "topk" "mean" "max" "softmax"
do
  echo "readout is ${readout}"
  for est_layers in 6 5 4
  do
    echo "est_layer is ${est_layers}"
    for est_hidden in 1024 512
    do
      if [ "$readout" = "topk" ]
      then
        for k in 2 1
        do
          echo "readout ${readout}, est_layers ${est_layers}, est_hidden${est_hidden} topk ${k}"
          tmux new -s r${readout}l${est_layers}h${est_hidden}k${k} -d
          tmux send-keys "source activate CSD" C-m
          tmux send-keys "
          python $code --hiddens $hiddens --readout_type $readout --dataset_dir_name $dataset \
          --dataset_size $dataset_size --net $net --batch_size $batch_size --layers $layers \
          --joint_in_layer $joint_in_layer --EEG_elec $EEG_elec --no_v_shuffle --joint_estimate \
          --joint_est_net GraphSage \
          --normalize_param --epochs $epochs --est_net_layers $est_layers --est_net_hiddens $est_hidden;
          tmux wait-for -S exp_done; " C-m\; wait-for exp_done
          #tmux send-keys "tmux kill-session -t r${readout}l${est_layers}h${est_hidden}k${k}" C-m
        done
      else
        echo "readout ${readout}, est_layers ${est_layers}, est_hidden${est_hidden}"
        tmux new -s r${readout}l${est_layers}h${est_hidden} -d
        tmux send-keys "source activate CSD" C-m
        tmux send-keys "
        python $code --hiddens $hiddens --readout_type $readout --dataset_dir_name $dataset \
        --dataset_size $dataset_size --net $net --batch_size $batch_size --layers $layers \
        --joint_in_layer $joint_in_layer --EEG_elec $EEG_elec --no_v_shuffle --joint_estimate \
        --joint_est_net GraphSage \
        --normalize_param --epochs $epochs --est_net_layers $est_layers --est_net_hiddens $est_hidden;
        tmux wait-for -S exp_done; " C-m\; wait-for exp_done
        #tmux send-keys "tmux kill-session -t r${readout}l${est_layers}h${est_hidden}k${k}" C-m
      fi
    done
  done
done