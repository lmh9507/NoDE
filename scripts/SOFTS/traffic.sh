export CUDA_VISIBLE_DEVICES=3
model_name=SOFTS

for seq_len in 720
do
for pred_len in 96 192 336 720
do
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./data/LTSF/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --e_layers 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 512 \
  --d_core 128 \
  --d_ff 512 \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --train_epochs 50 \
  --patience 50 \
  --lradj cosine \
  --des 'Exp' \
  --use_PIDE \
  --r1 45 \
  --r2 90 \
  --itr 1
done
done