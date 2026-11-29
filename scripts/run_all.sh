#!/bin/bash
# Train U-Net (GPU 0) and DeltaSegment (GPU 1) on all 5 folds in parallel, BUS-Set settings (Dice loss)
# Run from the repo root after preprocessing (processed/images, masks, lowfi)
#     bash scripts/run_all.sh            # or: PY=/path/to/python LOSS=focal bash scripts/run_all.sh
# Logs --> logs/<model>.log    Results --> runs/<model>/
PY=${PY:-python3}
LOSS=${LOSS:-dice}
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup $PY -u train.py --model unet --fold all --loss $LOSS > logs/unet.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=1 nohup $PY -u train.py --model deltasegment --fold all --loss $LOSS > logs/deltasegment.log 2>&1 < /dev/null &
echo "started unet (GPU 0) & deltasegment (GPU 1), loss=$LOSS --> see logs/"
