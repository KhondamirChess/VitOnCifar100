"""Training loop shared by vit/train.py and resnet/train.py.

The "budget" (data, epochs, batch, augmentation, label smoothing, warmup + cosine schedule, bf16 AMP)
is defined only here, so ViT and ResNet are trained under the same conditions.
Only the model and its optimizer differ (each script builds its own).

Each run writes to <out>/<name>/:
    config.json   all settings + params, forward FLOPs, GPU name
    log.jsonl     one JSON line per epoch (loss, accuracy, lr, time, ...)
    summary.json  final numbers (written when training finishes)
    last.pt       checkpoint after every epoch: rerunning the same command resumes from it
"""
import json
import math
import os
import time

import torch
import torch.nn as nn

from common.data import loaders


def add_budget_args(p):
    p.add_argument("--data", default="./data")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--warmup", type=int, default=10, help="warmup epochs")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--randaug", type=int, default=1, help="1 = RandAugment(2, 9), 0 = crop+flip only")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many steps per epoch")


def setup(seed):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    # bfloat16 autocast on Ampere and newer GPUs (no GradScaler needed); older GPUs (V100, T4) train in fp32.
    bf16_ok = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16_ok else None
    if device.type == "cuda" and not bf16_ok:
        print("GPU has no native bf16: training in fp32 (slower, same accuracy)")
    return device, amp_dtype


def param_groups(model, wd, is_decay):
    decay = [p for n, p in model.named_parameters() if is_decay(n, p)]
    no_decay = [p for n, p in model.named_parameters() if not is_decay(n, p)]
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step, total, warmup, base):
    """Linear warmup, then cosine decay to 0 (updated every step)."""
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * t))


def count_mflops(model, device):
    """Forward FLOPs for one 32x32 image (1 multiply-add = 2 FLOPs), in millions."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(torch.randn(1, 3, 32, 32, device=device))
        model.train()
        return fc.get_total_flops() / 1e6
    except Exception as e:  # FLOPs are for the report only, never block training
        print("FLOP count failed:", e)
        return None


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, channels_last=False):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        loss_sum += nn.functional.cross_entropy(out.float(), y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_sum / total, 100.0 * correct / total


def fit(args, model, opt, device, amp_dtype, run_dir, clip=0.0, channels_last=False):
    os.makedirs(run_dir, exist_ok=True)
    train_loader, test_loader = loaders(args.data, args.bs, args.randaug, args.workers)

    n_params = sum(p.numel() for p in model.parameters())
    mflops = count_mflops(model, device)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"model: {args.model}  params: {n_params / 1e6:.2f}M  fwd: {mflops} MFLOPs/img  device: {gpu}")
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "params_M": n_params / 1e6, "mflops": mflops, "gpu": gpu,
                   "torch": torch.__version__}, f, indent=2)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    steps_per_epoch = min(args.max_steps, len(train_loader)) if args.max_steps else len(train_loader)
    total_steps, warmup_steps = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch

    start_epoch, best = 0, 0.0
    ckpt_path = os.path.join(run_dir, "last.pt")
    log_path = os.path.join(run_dir, "log.jsonl")
    if os.path.exists(ckpt_path):  # resume after a crash / dropped SSH session
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        # Drop log lines written after the checkpoint (killed between log write and save).
        if os.path.exists(log_path):
            keep = [l for l in open(log_path) if l.strip() and json.loads(l)["epoch"] <= start_epoch]
            open(log_path, "w").writelines(keep)
        print(f"resumed from epoch {start_epoch}")
    elif os.path.exists(log_path):
        os.remove(log_path)  # stale log from a run without checkpoint
    if start_epoch >= args.epochs:
        print("already finished")
        return

    fwd = torch.compile(model) if args.compile else model
    log_f = open(log_path, "a")
    t_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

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
            if channels_last:
                x = x.to(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = fwd(x)
                loss = criterion(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip if clip > 0 else float("inf"))
            opt.step()
            loss_sum += loss.item() * y.numel()
            correct += (out.argmax(1) == y).sum().item()
            seen += y.numel()

        train_time = time.time() - t0
        test_loss, test_acc = evaluate(fwd, test_loader, device, amp_dtype, channels_last)
        best = max(best, test_acc)
        rec = dict(epoch=epoch + 1, lr=opt.param_groups[0]["lr"], train_loss=loss_sum / seen,
                   train_acc=100.0 * correct / seen, test_loss=test_loss, test_acc=test_acc,
                   grad_norm=float(grad_norm), epoch_time=time.time() - t0, img_per_s=seen / train_time,
                   peak_mem_GB=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(f"ep {epoch + 1:3d}/{args.epochs}  loss {rec['train_loss']:.3f}  train {rec['train_acc']:.1f}  "
              f"test {test_acc:.2f} (best {best:.2f})  {rec['epoch_time']:.0f}s  {rec['img_per_s']:.0f} img/s",
              flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, best=best), ckpt_path)

    summary = dict(name=args.name, model=args.model, final_test_acc=test_acc, best_test_acc=best,
                   params_M=n_params / 1e6, mflops=mflops,
                   train_hours_this_session=(time.time() - t_start) / 3600)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
