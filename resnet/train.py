"""Train a CIFAR ResNet (He et al., 2015) from scratch on CIFAR-100, with the same budget as the ViT.

Run from the repository root:
    python resnet/train.py --depth 56            # -> runs/resnet/resnet56
    python resnet/train.py --depth 20            # -> runs/resnet/resnet20
    python resnet/train.py --depth 56 --epochs 1 --max-steps 20   # 1-minute smoke test (delete the run after)

Optimizer: SGD + Nesterov momentum 0.9, lr 0.1, weight decay 5e-4 (not on BatchNorm / biases), no grad clipping.
Everything else (data, augmentation, epochs, batch, schedule, label smoothing) comes from common/engine.py.
Full description of the algorithm: resnet/README.md.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from common.engine import add_budget_args, fit, param_groups, setup
from resnet.model import resnet


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=None, help="default: resnet<depth>")
    p.add_argument("--out", default="./runs/resnet")
    p.add_argument("--depth", dest="resnet_depth", type=int, default=56, help="6n+2: 20, 32, 44, 56, 110")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    add_budget_args(p)
    args = p.parse_args()
    args.model = "resnet"
    args.name = args.name or f"resnet{args.resnet_depth}"
    return args


def main():
    args = get_args()
    device, amp_dtype = setup(args.seed)
    model = resnet(args.resnet_depth, num_classes=100).to(device).to(memory_format=torch.channels_last)
    # No weight decay on BatchNorm (gamma, beta) and the fc bias: all 1-D parameters.
    groups = param_groups(model, args.wd, lambda n, p: p.ndim >= 2)
    opt = torch.optim.SGD(groups, lr=args.lr, momentum=args.momentum, nesterov=True)
    fit(args, model, opt, device, amp_dtype, os.path.join(args.out, args.name), clip=0.0, channels_last=True)


if __name__ == "__main__":
    main()
