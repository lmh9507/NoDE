export CUDA_VISIBLE_DEVICES=5

model_name=iTransformer

for seq_len in 720
do
for pred_len in 96 192 336 720
do
python -u run.py \
  --is_training 1 \
  --root_path ./data/LTSF/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --e_layers 4 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --train_epochs 50 \
  --des 'Exp' \
  --d_model 512\
  --d_ff 512 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --use_PIDE \
  --r1 45 \
  --r2 90 \
  --itr 1
done
done