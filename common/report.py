"""Curves and comparison tables, shared by vit/analyze.py and compare/compare.py.

A run is named by its path under runs/, e.g. "vit/baseline" or "resnet/resnet56".
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = os.environ.get("RUNS", "./runs")
# Must be equal in every compared run (data, epochs, batch, augmentation, schedule).
SAME_BUDGET_KEYS = ["epochs", "bs", "randaug", "label_smoothing", "warmup"]
VIT_ARCH = ["patch", "dim", "depth", "heads", "mlp_ratio", "drop_path", "pos_emb", "pool"]
IGNORE = {"name", "out", "data", "workers", "compile", "params_M", "mflops", "gpu", "torch"}


def load(run):
    d = os.path.join(RUNS, run)
    cfg = json.load(open(os.path.join(d, "config.json")))
    log = [json.loads(l) for l in open(os.path.join(d, "log.jsonl")) if l.strip()]
    # Runs from the first version of train.py (ViT only) have no "model" / "params_M" in config.json.
    cfg.setdefault("model", "vit")
    if "params_M" not in cfg:
        summary = os.path.join(d, "summary.json")
        cfg["params_M"] = json.load(open(summary))["params_M"] if os.path.exists(summary) else float("nan")
    return cfg, log


def model_name(cfg):
    if cfg["model"] == "vit":
        return f"ViT p{cfg['patch']} D{cfg['dim']}x{cfg['depth']}"
    return f"ResNet-{cfg['resnet_depth']}"


def curves(runs, path):
    """runs: {run_name: (cfg, log)}. 2x2: loss, test acc, train-test gap, test acc vs. wall-clock."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for n, (_, log) in runs.items():
        ep = [r["epoch"] for r in log]
        (line,) = ax[0, 0].plot(ep, [r["train_loss"] for r in log], label=f"{n} train")
        ax[0, 0].plot(ep, [r["test_loss"] for r in log], "--", color=line.get_color(), label=f"{n} test")
        ax[0, 1].plot(ep, [r["test_acc"] for r in log], label=n)
        ax[1, 0].plot(ep, [r["train_acc"] - r["test_acc"] for r in log], label=n)
        hours, t = [], 0.0
        for r in log:
            t += r["epoch_time"] / 3600
            hours.append(t)
        ax[1, 1].plot(hours, [r["test_acc"] for r in log], label=n)
    ax[0, 0].set(xlabel="epoch", ylabel="loss", title="Loss (train solid, test dashed)")
    ax[0, 1].set(xlabel="epoch", ylabel="test top-1 (%)", title="Test accuracy")
    ax[1, 0].set(xlabel="epoch", ylabel="train acc - test acc (%p)",
                 title="Generalisation gap (train acc uses augmented images)")
    ax[1, 1].set(xlabel="training time (h)", ylabel="test top-1 (%)", title="Test accuracy vs. wall-clock")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("saved", path)


def table(runs, path, check_keys=()):
    """Markdown table; warns if the runs differ in budget keys (+ check_keys)."""
    names = list(runs)
    base_cfg, base_log = runs[names[0]]
    base_final = base_log[-1]["test_acc"]
    warnings = []
    lines = ["| run | model | params (M) | fwd MFLOPs/img | changed vs. " + names[0] +
             " | final test acc | best test acc | final train acc | Δ final | ep→50% | ep→60% | train time (h) | img/s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        cfg, log = runs[n]
        diff = {k: cfg[k] for k in cfg if k not in IGNORE and cfg[k] != base_cfg.get(k)}
        if cfg["model"] != "vit":
            diff = {k: v for k, v in diff.items() if k not in VIT_ARCH}
        bad = [k for k in SAME_BUDGET_KEYS + list(check_keys) if k in diff]
        if bad:
            warnings.append(f"{n} differs from {names[0]} in {bad}: not a same-budget comparison")
        if len(log) < cfg["epochs"]:
            warnings.append(f"{n} has only {len(log)}/{cfg['epochs']} epochs (unfinished)")
        last = log[-1]
        hours = sum(r["epoch_time"] for r in log) / 3600
        ips = sum(r.get("img_per_s", 0) for r in log) / len(log)
        reach = [next((r["epoch"] for r in log if r["test_acc"] >= t), "-") for t in (50, 60)]
        mf = f"{cfg['mflops']:.0f}" if cfg.get("mflops") else "-"
        lines.append(f"| {n} | {model_name(cfg)} | {cfg['params_M']:.2f} | {mf} | {diff or '-'} | "
                     f"{last['test_acc']:.2f} | {max(r['test_acc'] for r in log):.2f} | "
                     f"{last['train_acc']:.2f} | {last['test_acc'] - base_final:+.2f} | {reach[0]} | {reach[1]} | {hours:.2f} | {ips:.0f} |")
    md = "\n".join(lines)
    md += "\n\nOne seed per run: treat |Δ| <= ~1%p as no difference.\n"
    gpus = sorted({runs[n][0].get("gpu", "?") for n in names})
    md += f"GPU: {', '.join(gpus)}" + (" (different GPUs: compare times with care)\n" if len(gpus) > 1 else "\n")
    for w in warnings:
        print("WARNING:", w)
        md += f"\n**WARNING:** {w}"
    open(path, "w").write(md + "\n")
    print(md)
    print("saved", path)
