export CUDA_VISIBLE_DEVICES=0,1,2,3


# AOPD

# Subject-Dependent
python -u run.py --method EEGConformer \
--task_name supervised --is_training 1 --root_path ./dataset/200Hz/ --model_id S-AOPD-Dep-Subject-Disc --model EEGConformer --data MultiDatasets \
--training_datasets AOPD \
--testing_datasets AOPD \
--e_layers 6 --batch_size 128 --n_heads 8 --d_model 128 --d_ff 256 --cross_val mccv --evaluate_protocol dependent --label_type subject_id --swa \
--des 'Exp' --itr 5 --learning_rate 0.0001 --train_epochs 100 --patience 10