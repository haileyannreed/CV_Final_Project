#!/bin/bash
# pseudo-color experiment: build processed_rgb, then train both models (Dice loss) on it
export PYTHONUSERBASE=$HOME/CV_Final_Project/.pyuser
cd $HOME/CV_Final_Project
python3 -u scripts/make_pseudocolor.py --src processed --out_dir processed_rgb --k 3 || exit 1
CUDA_VISIBLE_DEVICES=0 python3 -u train.py --model unet --fold all --loss dice --data_dir processed_rgb --out_dir runs_rgb > logs/unet_rgb.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 -u train.py --model deltasegment --fold all --loss dice --data_dir processed_rgb --out_dir runs_rgb > logs/deltasegment_rgb.log 2>&1 &
wait
for m in unet deltasegment; do python3 evaluate.py --pred_dir runs_rgb/$m/predictions --masks_dir processed/masks --out_dir runs_rgb/$m/eval_all > logs/${m}_rgb_eval.log 2>&1; done
echo ALL DONE
