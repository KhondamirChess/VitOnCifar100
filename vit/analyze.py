"""ViT ablations: curves, comparison table, and position-embedding similarity (paper Fig. 7, centre).

Run from the repository root:
    python vit/analyze.py baseline no_pos          # compares runs/vit/baseline and runs/vit/no_pos
Writes runs/vit/compare_<names>.png, runs/vit/compare_<names>.md and runs/vit/<name>/pos_sim.png.
For ViT vs. ResNet use compare/compare.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from common.report import RUNS, curves, load, table
from vit.model import ViT

# Must also be equal when comparing two ViT runs (one-change ablations).
VIT_KEYS = ["patch", "dim", "depth", "heads", "lr", "wd"]


def pos_similarity(name):
    cfg, _ = load(f"vit/{name}")
    if cfg["pos_emb"] == "none":
        return
    ck = torch.load(os.path.join(RUNS, "vit", name, "last.pt"), map_location="cpu")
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
    path = os.path.join(RUNS, "vit", name, "pos_sim.png")
    fig.savefig(path, dpi=130)
    print("saved", path)


if __name__ == "__main__":
    names = sys.argv[1:]
    runs = {n: load(f"vit/{n}") for n in names}
    tag = "_vs_".join(names)
    curves(runs, os.path.join(RUNS, "vit", f"compare_{tag}.png"))
    table(runs, os.path.join(RUNS, "vit", f"compare_{tag}.md"), check_keys=VIT_KEYS)
    for n in names:
        pos_similarity(n)
