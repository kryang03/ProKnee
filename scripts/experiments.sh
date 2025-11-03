#!/bin/bash

# 实验1: baseline
BATCH_SIZE=512 NUM_EPOCHS=20 ENCODING_TYPE=feature_engineering ./run_training.sh

# 实验2: 位置编码
BATCH_SIZE=512 NUM_EPOCHS=20 ENCODING_TYPE=positional ./run_training.sh

# 实验3: 大batch
BATCH_SIZE=1024 NUM_EPOCHS=20 ENCODING_TYPE=feature_engineering ./run_training.sh

# 实验4: 高精度
BATCH_SIZE=256 NUM_EPOCHS=30 LEARNING_RATE=5e-5 ./run_training.sh