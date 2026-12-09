#!/usr/bin/env bash
# ViT runs. From the repository root, inside tmux:  bash vit/run.sh 2>&1 | tee vit.log
# A killed run resumes from runs/vit/<name>/last.pt when you start the script again.
set -e
cd "$(dirname "$0")/.."

# Stage 1 (required): the ViT side of ViT vs. ResNet
python vit/train.py --name baseline                    # learn1d pos-emb, patch 4, CLS token

# Stage 2 (optional): ablations, ONE change vs. baseline
python vit/train.py --name no_pos --pos-emb none
python vit/analyze.py baseline no_pos
python vit/train.py --name pos2d  --pos-emb learn2d
python vit/train.py --name patch8 --patch 8
python vit/analyze.py baseline pos2d patch8
