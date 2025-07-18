#!/bin/bash

# for proto and bird-mae base
prototype_lrs=(0.04 0.05 0.03 0.02 0.01 0.005)
# Define the learning rates you want to try
last_layer_lrs=(1e-2 3e-2 5e-2 1e-3 3e-3 3e-3)

for proto_lr in "${prototype_lrs[@]}"; do
  for last_layer_lr in "${last_layer_lrs[@]}"; do
    echo "Running experiment with last lr=${last_layer_lr} and proto lr=${proto_lr}"
    
    python main.py \
        trainer.max_epochs=30 \
        optimizer.prototype_lr=$proto_lr \
        optimizer.lr=$last_layer_lr 
  done
done