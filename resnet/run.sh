#!/usr/bin/env bash
# ResNet runs on CIFAR-100, same budget as the ViT (200 epochs, batch 256, RandAugment, label smoothing 0.1,
# 10-epoch warmup + cosine). Full algorithm and remote-GPU instructions: resnet/README.md.
#
# From the repository root, inside tmux:
#   tmux new -s resnet
#   bash resnet/run.sh 2>&1 | tee resnet.log
#   (detach: Ctrl-b d   reattach: tmux attach -t resnet)
# A killed run resumes from runs/resnet/<name>/last.pt when you start the script again.
set -e
cd "$(dirname "$0")/.."

# Required: same budget as vit/baseline
python resnet/train.py --depth 56          # -> runs/resnet/resnet56   (0.86M params)
python resnet/train.py --depth 20          # -> runs/resnet/resnet20   (0.28M params)

# Optional: a deeper ResNet and the classic recipe without RandAugment (NOT same budget, marked in the table)
if [ "${EXTRA:-0}" = "1" ]; then
  python resnet/train.py --depth 110
  python resnet/train.py --depth 56 --randaug 0 --name resnet56_noRA
fi

echo "done. results in runs/resnet/"
