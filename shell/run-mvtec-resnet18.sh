#!/bin/bash

datapath=/home/c379/lzy/GLASS-main/datasets/MVTec
augpath=/home/c379/lzy/GLASS-main/datasets/dtd/images
classes=('carpet' 'grid' 'leather' 'tile' 'wood' 'bottle' 'cable' 'capsule' 'hazelnut' 'metal_nut' 'pill' 'screw' 'toothbrush' 'transistor' 'zipper')
flags=($(for class in "${classes[@]}"; do echo '-d '"${class}"; done))

# 强制进入正确的项目根目录
cd /home/c379/lzy/GLASS-main

# 删除可能塞满硬盘的备份代码，如果需要可以自己手动备份

python main.py \
    --results_path /home/c379/lzy/GLASS-main/results \
    --run_name exp_final_clean \
    --gpu 0 \
    --seed 0 \
  net \
    -b resnet18 \
    -le layer2 \
    -le layer3 \
    --pretrain_embed_dimension 384 \
    --target_embed_dimension 1536 \
    --patchsize 3 \
    --meta_epochs 128 \
    --eval_epochs 1 \
    --dsc_layers 2 \
    --dsc_hidden 1024 \
    --pre_proj 1 \
    --mining 1 \
    --noise 0.015 \
    --radius 0.75 \
    --p 0.5 \
    --step 5 \
    --limit 392 \
  dataset \
    --distribution 0 \
    --mean 0.5 \
    --std 0.1 \
    --fg 0 \
    --rand_aug 1 \
    --batch_size 8 \
    --resize 288 \
    --imagesize 288 "${flags[@]}" mvtec $datapath $augpath