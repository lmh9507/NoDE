
model_name=CASA
seq_len=720
root_path=./
model_id_name=solar

# our method
kernel=3
learning_rate=0.00015

python -u run.py \
  --is_training 1 \
  --root_path ./data/LTSF/solar/ \
  --data_path solar_AL.txt \
  --model_id $model_id_name'_'$seq_len'_'$pred_len \
  --model $model_name \
  --data Solar \
  --features M \
  --seq_len $seq_len \
  --pred_len 96 \
  --e_layers 4 \
  --enc_in 137 \
  --dec_in 137 \
  --c_out 137 \
  --d_model 512 \
  --kernel $kernel \
  --learning_rate $learning_rate \
  --batch_size 32 \
  --lradj cosine \
  --train_epochs 10 \
  --patience 10 \
  --use_PIDE \
  --r1 360 \
  --r2 360 \
  --des 'Exp_'$kernel'_'$stride'_'$stem_kernel_size'_'$learning_rate \
  --itr 1


python -u run.py \
  --is_training 1 \
  --root_path ./data/LTSF/solar/ \
  --data_path solar_AL.txt \
  --model_id $model_id_name'_'$seq_len'_'$pred_len \
  --model $model_name \
  --data Solar \
  --features M \
  --seq_len $seq_len \
  --pred_len 192 \
  --e_layers 4 \
  --enc_in 137 \
  --dec_in 137 \
  --c_out 137 \
  --d_model 512 \
  --kernel $kernel \
  --learning_rate $learning_rate \
  --batch_size 32 \
  --lradj cosine \
  --train_epochs 10 \
  --patience 10 \
  --use_PIDE \
  --r1 45 \
  --r2 45 \
  --des 'Exp_'$kernel'_'$stride'_'$stem_kernel_size'_'$learning_rate \
  --itr 1


python -u run.py \
  --is_training 1 \
  --root_path ./data/LTSF/solar/ \
  --data_path solar_AL.txt \
  --model_id $model_id_name'_'$seq_len'_'$pred_len \
  --model $model_name \
  --data Solar \
  --features M \
  --seq_len $seq_len \
  --pred_len 336 \
  --e_layers 4 \
  --enc_in 137 \
  --dec_in 137 \
  --c_out 137 \
  --d_model 512 \
  --kernel $kernel \
  --learning_rate $learning_rate \
  --batch_size 32 \
  --lradj cosine \
  --train_epochs 10 \
  --patience 10 \
  --use_PIDE \
  --r1 180 \
  --r2 180 \
  --des 'Exp_'$kernel'_'$stride'_'$stem_kernel_size'_'$learning_rate \
  --itr 1


python -u run.py \
  --is_training 1 \
  --root_path ./data/LTSF/solar/ \
  --data_path solar_AL.txt \
  --model_id $model_id_name'_'$seq_len'_'$pred_len \
  --model $model_name \
  --data Solar \
  --features M \
  --seq_len $seq_len \
  --pred_len 720 \
  --e_layers 4 \
  --enc_in 137 \
  --dec_in 137 \
  --c_out 137 \
  --d_model 512 \
  --kernel $kernel \
  --learning_rate $learning_rate \
  --batch_size 32 \
  --lradj cosine \
  --train_epochs 10 \
  --patience 10 \
  --use_PIDE \
  --r1 45 \
  --r2 720 \
  --des 'Exp_'$kernel'_'$stride'_'$stem_kernel_size'_'$learning_rate \
  --itr 1


