"""Curves, comparison table, and position-embedding similarity (paper Fig. 7, centre).

    python analyze.py baseline no_pos            # compares runs/baseline and runs/no_pos
Writes runs/compare_<names>.png, runs/compare_<names>.md and runs/<name>/pos_sim.png.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from vit import ViT

OUT = os.environ.get("RUNS", "./runs")
SAME_BUDGET_KEYS = ["epochs", "bs", "patch", "dim", "depth", "heads", "lr", "wd", "randaug"]


def load(name):
    d = os.path.join(OUT, name)
    cfg = json.load(open(os.path.join(d, "config.json")))
    log = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    return cfg, log


def curves(names, runs, tag):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n in names:
        _, log = runs[n]
        ep = [r["epoch"] for r in log]
        ax[0].plot(ep, [r["train_loss"] for r in log], label=f"{n} train")
        ax[0].plot(ep, [r["test_loss"] for r in log], "--", label=f"{n} test")
        ax[1].plot(ep, [r["test_acc"] for r in log], label=n)
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss")
    ax[1].set(xlabel="epoch", ylabel="test top-1 (%)", title="Test accuracy")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    path = os.path.join(OUT, f"compare_{tag}.png")
    fig.savefig(path, dpi=130)
    print("saved", path)


def table(names, runs, tag):
    base_cfg = runs[names[0]][0]
    lines = ["| run | changed vs. " + names[0] + " | final test acc | best test acc | final train acc | Δ final |",
             "|---|---|---|---|---|---|"]
    base_final = runs[names[0]][1][-1]["test_acc"]
    for n in names:
        cfg, log = runs[n]
        diff = {k: cfg[k] for k in cfg if k not in ("name",) and cfg[k] != base_cfg.get(k)}
        bad = [k for k in SAME_BUDGET_KEYS if k in diff]
        if bad:
            print(f"WARNING: {n} differs from baseline in budget keys {bad}: not a same-budget comparison")
        last = log[-1]
        lines.append(f"| {n} | {diff or '-'} | {last['test_acc']:.2f} | {max(r['test_acc'] for r in log):.2f} | "
                     f"{last['train_acc']:.2f} | {last['test_acc'] - base_final:+.2f} |")
    md = "\n".join(lines)
    path = os.path.join(OUT, f"compare_{tag}.md")
    open(path, "w").write(md + "\n\nSingle seed: treat |Δ| <= ~1%p as no difference.\n")
    print(md)


def pos_similarity(name):
    cfg, _ = load(name)
    if cfg["pos_emb"] == "none":
        return
    ck = torch.load(os.path.join(OUT, name, "last.pt"), map_location="cpu")
    m = ViT(patch_size=cfg["patch"], dim=cfg["dim"], depth=cfg["depth"], heads=cfg["heads"],
            mlp_ratio=cfg["mlp_ratio"], pos_emb=cfg["pos_emb"], pool=cfg["pool"])
    m.load_state_dict(ck["model"])
    pe = m.position_embedding()[0].detach()                    # (N, D)
    sim = F.cosine_similarity(pe[:, None], pe[None], dim=-1)   # (N, N)
    g = m.grid
    fig, axes = plt.subplots(g, g, figsize=(g, g))
    for i in range(g * g):
        a = axes[i // g, i % g]
        a.imshow(sim[i].reshape(g, g), vmin=-1, vmax=1, cmap="viridis")
        a.axis("off")
    fig.suptitle(f"{name}: cosine similarity of patch position embeddings")
    path = os.path.join(OUT, name, "pos_sim.png")
    fig.savefig(path, dpi=130)
    print("saved", path)


if __name__ == "__main__":
    names = sys.argv[1:]
    runs = {n: load(n) for n in names}
    tag = "_vs_".join(names)
    curves(names, runs, tag)
    table(names, runs, tag)
    for n in names:
        pos_similarity(n)
