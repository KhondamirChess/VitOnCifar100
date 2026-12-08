#!/usr/bin/env bash
# Run inside tmux on the RTX 4090 machine:
#   tmux new -s vit
#   bash run_all.sh 2>&1 | tee runs_all.log
#   (detach: Ctrl-b d   reattach: tmux attach -t vit)
# Every run uses the SAME budget (200 epochs, 32x32, same model size); only ONE flag changes.
# A killed run resumes from runs/<name>/last.pt when you start the script again.
set -e
mkdir -p runs

# Stage 1 (required comparison): does the position embedding matter?
python train.py --name baseline                       # learn1d pos-emb, patch 4, CLS token
python train.py --name no_pos      --pos-emb none
python analyze.py baseline no_pos

# Stage 2 (optional, run if time allows)
python train.py --name pos2d       --pos-emb learn2d
python train.py --name patch8      --patch 8
python analyze.py baseline pos2d patch8
