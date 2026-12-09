#!/usr/bin/env bash
# Everything on one machine: ViT baseline, ResNet-56/20, then the comparison.
#   tmux new -s all ; bash run_all.sh 2>&1 | tee runs_all.log
set -e
cd "$(dirname "$0")"
python vit/train.py --name baseline
bash resnet/run.sh
python compare/compare.py vit/baseline resnet/resnet20 resnet/resnet56
