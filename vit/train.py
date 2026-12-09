"""Train a ViT from scratch on CIFAR-100.

Run from the repository root:
    python vit/train.py --name baseline                    # -> runs/vit/baseline
    python vit/train.py --name no_pos --pos-emb none       # change ONE setting vs. baseline

Optimizer: AdamW lr 1e-3, wd 0.05 (not on biases, LayerNorm, pos-emb, CLS), grad-norm clip 1.0.
Everything else (data, augmentation, epochs, batch, schedule, label smoothing) comes from common/engine.py,
so the ResNet runs (resnet/train.py) use the same budget.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from common.engine import add_budget_args, fit, param_groups, setup
from vit.model import ViT


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="baseline")
    p.add_argument("--out", default="./runs/vit")
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--pos-emb", default="learn1d", choices=["learn1d", "learn2d", "none"])
    p.add_argument("--pool", default="cls", choices=["cls", "gap"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0, help="grad-norm clipping, 0 = off")
    add_budget_args(p)
    args = p.parse_args()
    args.model = "vit"
    return args


def main():
    args = get_args()
    device, amp_dtype = setup(args.seed)
    model = ViT(img_size=32, patch_size=args.patch, num_classes=100, dim=args.dim, depth=args.depth,
                heads=args.heads, mlp_ratio=args.mlp_ratio, drop_path=args.drop_path,
                pos_emb=args.pos_emb, pool=args.pool).to(device)
    # No weight decay on biases, LayerNorm, position embeddings and class token.
    groups = param_groups(model, args.wd, lambda n, p: p.ndim >= 2 and "pos" not in n and "cls" not in n)
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.999))
    fit(args, model, opt, device, amp_dtype, os.path.join(args.out, args.name), clip=args.clip)


if __name__ == "__main__":
    main()
