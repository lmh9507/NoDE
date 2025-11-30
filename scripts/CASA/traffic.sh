#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
model_name=CASA
seq_len=720
root_path=./data/LTSF/traffic/
model_id_name=traffic

# our method
kernel=3
learning_rate=0.001

python -u run.py \
  --is_training 1 \
  --root_path $root_path \
  --data_path traffic.csv \
  --model_id ${model_id_name}_${seq_len}_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len 96 \
  --e_layers 4 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 256 \
  --kernel $kernel \
  --learning_rate $learning_rate \
  --batch_size 32 \
  --lradj cosine \
  --train_epochs 50 \
  --patience 50 \
  --use_PIDE \
  --r1 360 \
  --r2 720 \
  --des "Exp_${kernel}_${learning_rate}" \
  --itr 1

python -u run.py \
  --is_training 1 \
  --root_path $root_path \
  --data_path traffic.csv \
  --model_id ${model_id_name}_${seq_len}_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len 192 \
  --e_layers 4 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 256 \
  --kernel $kernel \
  --learning_rate $learning_rate \
  --batch_size 32 \
  --lradj cosine \
  --train_epochs 50 \
  --patience 50 \
  --use_PIDE \
  --r1 720 \
  --r2 720 \
  --des "Exp_${kernel}_${learning_rate}" \
  --itr 1

python -u run.py \
  --is_training 1 \
  --root_path $root_path \
  --data_path traffic.csv \
  --model_id ${model_id_name}_${seq_len}_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len 336 \
  --e_layers 4 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 256 \
  --kernel $kernel \
  --learning_rate $learning_rate \
  --batch_size 32 \
  --lradj cosine \
  --train_epochs 50 \
  --patience 50 \
  --use_PIDE \
  --r1 45 \
  --r2 720 \
  --des "Exp_${kernel}_${learning_rate}" \
  --itr 1

python -u run.py \
  --is_training 1 \
  --root_path $root_path \
  --data_path traffic.csv \
  --model_id ${model_id_name}_${seq_len}_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len 720 \
  --e_layers 4 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 256 \
  --kernel $kernel \
  --learning_rate $learning_rate \
  --batch_size 32 \
  --lradj cosine \
  --train_epochs 50 \
  --patience 50 \
  --use_PIDE \
  --r1 360 \
  --r2 720 \
  --des "Exp_${kernel}_${learning_rate}" \
  --itr 1
