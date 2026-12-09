"""ViT vs. ResNet under the same budget: curves + table for compare/REPORT.md.

Run from the repository root (after copying runs/resnet/ back from the GPU machine):
    python compare/compare.py vit/baseline resnet/resnet20 resnet/resnet56
Writes runs/compare/<tag>.png and runs/compare/<tag>.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.report import RUNS, curves, load, table

if __name__ == "__main__":
    names = sys.argv[1:] or ["vit/baseline", "resnet/resnet20", "resnet/resnet56"]
    runs = {n: load(n) for n in names}
    out = os.path.join(RUNS, "compare")
    os.makedirs(out, exist_ok=True)
    tag = "_vs_".join(n.replace("/", "-") for n in names)
    curves(runs, os.path.join(out, f"{tag}.png"))
    table(runs, os.path.join(out, f"{tag}.md"))
