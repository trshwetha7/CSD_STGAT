# code for automatically running experiments
# for tmux scripting, see https://www.peterdebelak.com/blog/tmux-scripting/
code=main_pred.py
dataset=large_mixed_dataset_EEG_elec_256_Subject_1
dataset_size=300
batch_size=50
EEG_elec=256
epochs=8
hiddens=2048
net=GraphSage
layers=5
joint_in_layer=3

# C-m stands for enter
for c in $(seq 2 4)
do
  echo "${}-classes prediction"
  tmux new -s ${c}-classes  -d
  tmux send-keys "source activate CSD" C-m
  tmux send-keys "
  python $code --hiddens $hiddens --classes $c --dataset_dir_name $dataset --dataset_size $dataset_size --net $net --batch_size $batch_size --layers $layers --joint_in_layer $joint_in_layer --EEG_elec $EEG_elec --no_v_shuffle --joint_estimate --normalize_param --epochs $epochs;
  tmux wait-for -S exp_done; " C-m\; wait-for exp_done
  tmux send-keys "tmux kill-session -t ${c}-classes" C-m
done