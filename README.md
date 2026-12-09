# ViT vs. ResNet on CIFAR-100 (from scratch, same budget)

```
common/    shared: data + augmentation (data.py), training loop (engine.py), tables/curves (report.py)
vit/       ViT: model.py, train.py, analyze.py (ablations + pos-emb plot), run.sh, NOTES.md
resnet/    ResNet: model.py, train.py, run.sh, README.md (full algorithm + remote-GPU guide)
compare/   compare.py (ViT vs. ResNet table + curves), REPORT.md (the report)
runs/      results: runs/vit/<name>/, runs/resnet/<name>/, runs/compare/
```

Run everything from the repository root:

```bash
pip install -r requirements.txt
python vit/train.py --name baseline                 # ViT        -> runs/vit/baseline
bash resnet/run.sh                                  # ResNet-56, ResNet-20 -> runs/resnet/...
python compare/compare.py vit/baseline resnet/resnet20 resnet/resnet56
```

Training on a remote GPU, step by step: `resnet/README.md`, section 2.
