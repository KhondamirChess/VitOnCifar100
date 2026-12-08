"""Train a ViT from scratch on CIFAR-100.

Example:
    python train.py --name baseline
    python train.py --name no_pos --pos-emb none        # change ONE setting vs. baseline
Results go to runs/<name>/: config.json, log.jsonl (one line per epoch), summary.json, last.pt.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

from vit import ViT

MEAN, STD = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./runs")
    # model
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--pos-emb", default="learn1d", choices=["learn1d", "learn2d", "none"])
    p.add_argument("--pool", default="cls", choices=["cls", "gap"])
    # optimisation
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=10, help="warmup epochs")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0, help="grad-norm clipping (paper uses 1.0)")
    p.add_argument("--randaug", type=int, default=1, help="1 = RandAugment(2, 9), 0 = crop+flip only")
    # system
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many steps per epoch")
    return p.parse_args()


def loaders(args):
    train_tf = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]
    if args.randaug:
        train_tf.append(T.RandAugment(num_ops=2, magnitude=9))
    train_tf += [T.ToTensor(), T.Normalize(MEAN, STD)]
    test_tf = [T.ToTensor(), T.Normalize(MEAN, STD)]
    tr = torchvision.datasets.CIFAR100(args.data, train=True, download=True, transform=T.Compose(train_tf))
    te = torchvision.datasets.CIFAR100(args.data, train=False, download=True, transform=T.Compose(test_tf))
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    return (torch.utils.data.DataLoader(tr, args.bs, shuffle=True, drop_last=True, **kw),
            torch.utils.data.DataLoader(te, 512, shuffle=False, **kw))


def lr_at(step, total, warmup, base):
    """Linear warmup, then cosine decay to 0 (per step)."""
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        loss_sum += nn.functional.cross_entropy(out.float(), y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_sum / total, 100.0 * correct / total


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # AMP: bfloat16 on GPU (RTX 4090 supports it, no GradScaler needed).
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = os.path.join(args.out, args.name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_loader, test_loader = loaders(args)
    model = ViT(img_size=32, patch_size=args.patch, num_classes=100, dim=args.dim, depth=args.depth,
                heads=args.heads, mlp_ratio=args.mlp_ratio, drop_path=args.drop_path,
                pos_emb=args.pos_emb, pool=args.pool).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M  tokens: {model.patch_embed.num_patches}  device: {device}")

    # No weight decay on biases, LayerNorm, position embeddings and class token.
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "pos" not in n and "cls" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "pos" not in n and "cls" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.999))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    steps_per_epoch = len(train_loader) if not args.max_steps else min(args.max_steps, len(train_loader))
    total_steps, warmup_steps = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch

    start_epoch, best = 0, 0.0
    ckpt_path = os.path.join(run_dir, "last.pt")
    if os.path.exists(ckpt_path):  # resume after a crash / killed tmux session
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start_epoch}")
    if start_epoch >= args.epochs:
        print("already finished")
        return

    fwd = torch.compile(model) if args.compile else model
    log_f = open(os.path.join(run_dir, "log.jsonl"), "a")
    t_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        loss_sum = correct = seen = 0
        for i, (x, y) in enumerate(train_loader):
            if i >= steps_per_epoch:
                break
            step = epoch * steps_per_epoch + i
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, warmup_steps, args.lr)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = fwd(x)
                loss = criterion(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            loss_sum += loss.item() * y.numel()
            correct += (out.argmax(1) == y).sum().item()
            seen += y.numel()

        test_loss, test_acc = evaluate(fwd, test_loader, device, amp_dtype)
        best = max(best, test_acc)
        rec = dict(epoch=epoch + 1, lr=opt.param_groups[0]["lr"], train_loss=loss_sum / seen,
                   train_acc=100.0 * correct / seen, test_loss=test_loss, test_acc=test_acc,
                   grad_norm=float(grad_norm), epoch_time=time.time() - t0)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(f"ep {epoch + 1:3d}/{args.epochs}  loss {rec['train_loss']:.3f}  train {rec['train_acc']:.1f}  "
              f"test {test_acc:.2f} (best {best:.2f})  {rec['epoch_time']:.0f}s", flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, best=best), ckpt_path)

    summary = dict(name=args.name, final_test_acc=test_acc, best_test_acc=best, params_M=n_params / 1e6,
                   train_hours_this_session=(time.time() - t_start) / 3600)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
