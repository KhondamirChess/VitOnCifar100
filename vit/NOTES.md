# ViT on CIFAR-100: research notes

## 0. Setup (same for every run)

| item | value |
|---|---|
| data | CIFAR-100, 50k train / 10k test, 32x32 (no upscaling) |
| model | ViT from scratch (`vit/model.py`): patch 4 → 8x8 = 64 tokens + [CLS], D=384, depth 7, 6 heads, MLP 1536, ~12.5M params |
| training | 200 epochs, batch 256, AdamW lr 1e-3, wd 0.05, 10-epoch warmup + cosine, grad clip 1.0, bf16 AMP |
| regularisation | random crop + flip + RandAugment(2,9), label smoothing 0.1, stochastic depth 0.1 |
| metric | top-1 test accuracy at the **final** epoch (best epoch shown too, but not used for conclusions) |
| seeds | 1 run per setting → |Δ| ≤ ~1%p = **no difference** |

Note: no pretraining. The paper's numbers (CIFAR-100 ≈ 94.5%) come from JFT-300M pretraining plus fine-tuning, so this setup is expected to be far below them.

---

## 1. Predictions (written BEFORE training, 2026-12-08)

### Stage 1: baseline (1D learned pos-emb) vs. no position embedding

**Baseline (`baseline`)**
- Converges smoothly: loss falls fast for the first ~30 epochs, then slowly; no divergence thanks to warmup + clipping.
- Final test accuracy: **~60–68%** (my point estimate: 65%).
- Because of the strong augmentation, train accuracy stays close to test accuracy, or below it, for most of training. The train-test gap grows at the end, when the LR goes to 0.
- The learned position embeddings show 2D structure (paper Fig. 7): nearby patches are similar, and row/column stripes are visible, even though the model only sees a 1D index.

**No position embedding (`no_pos`)**
- Expected: **2–6%p lower** than baseline (point estimate −4%p), so a real difference (> 1%p).
- Why: without E_pos, self-attention is permutation-invariant. The model sees a *bag of 64 patches* and cannot tell where each patch is. On ImageNet the paper (Table 8, Appendix D.4) reports 61.4 vs. 64.2 (−2.8) for no-pos vs. 1D.
- Why it is NOT a collapse to chance: each 4x4 patch already carries local colour/texture, and the class can often be guessed from "which textures are present". With only 64 tokens, layout matters less than at high resolution.
- The training curve should look the same shape, just lower (underfits more: lower train accuracy too).

### Stage 2 (optional)

**2D learned pos-emb (`pos2d`) vs. baseline:** **no difference** (|Δ| ≤ 1%p). Paper Table 8: 1D 64.2 vs. 2D 64.0. The 1D embedding learns the 2D structure by itself.

**Patch 8 (`patch8`) vs. patch 4:** **clearly worse, −5 to −10%p.** Only 4x4 = 16 tokens, so attention has much less to work with and each token is a coarse 8x8 region of a tiny image. The paper also finds smaller patches better (B/16 > B/32) at higher compute. patch8 trains ~3–4x faster per epoch.

---

## 2. Results (fill in after training)

Paste `runs/vit/compare_baseline_vs_no_pos.md` here and add `runs/vit/compare_baseline_vs_no_pos.png`.

| run | changed | final test acc | Δ vs baseline | prediction | matches? |
|---|---|---|---|---|---|
| baseline | – | 65.21 | – | ~65% | yes |
| no_pos | pos-emb: none |  |  | −2…−6%p |  |
| pos2d | pos-emb: 2D |  |  | ±1%p |  |
| patch8 | patch 8 |  |  | −5…−10%p |  |

**Interpretation:** for each row: was the prediction right? If not, why? Check the curves (underfit vs. overfit), train vs. test accuracy, and `pos_sim.png`.

---

## 3. One-page paper summary (draft)

**Problem.** CNNs dominate vision; Transformers dominate NLP. Can a *pure* Transformer, with almost no image-specific design, match CNNs on image classification?

**Key idea.** Treat an image as a sequence of 16x16 patches ("words"). Each patch is linearly projected to D dims; a learnable [CLS] token and learned 1D position embeddings are added; a standard pre-norm Transformer encoder follows; the classifier reads the [CLS] output. The only 2D-specific steps are the patch split and position-embedding interpolation when fine-tuning at a higher resolution.

**Main finding.** ViT has weaker inductive biases than CNNs (no locality or translation equivariance built in). With ImageNet-1k alone it is *worse* than ResNets of similar size. With large-scale pretraining (ImageNet-21k, JFT-300M) it matches or beats the state of the art and needs **2–4x less pretraining compute**. Scale beats inductive bias (Fig. 3–5).

**Main table (Table 2, top-1 %, fine-tuned after pretraining):**

| model (pretrain) | ImageNet | CIFAR-10 | CIFAR-100 | Pets | Flowers | VTAB-19 | TPUv3-core-days |
|---|---|---|---|---|---|---|---|
| ViT-H/14 (JFT) | 88.55 | 99.50 | 94.55 | 97.56 | 99.68 | 77.63 | 2.5k |
| ViT-L/16 (JFT) | 87.76 | 99.42 | 93.90 | 97.32 | 99.74 | 76.28 | 0.68k |
| ViT-L/16 (I21k) | 85.30 | 99.15 | 93.25 | 94.67 | 99.61 | 72.72 | 0.23k |
| BiT-L ResNet152x4 (JFT) | 87.54 | 99.37 | 93.51 | 96.62 | 99.63 | 76.29 | 9.9k |
| Noisy Student EffNet-L2 | 88.5 | – | – | – | – | – | 12.3k |

**Analysis worth knowing:** learned position embeddings recover 2D structure (Fig. 7); some heads attend globally already in the lowest layers, and the attention distance grows with depth (Fig. 7 right); 1D/2D/relative position embeddings perform about the same, and no position embedding is clearly worse (Table 8); CLS and GAP pooling are equal once the LR is tuned for each (Fig. 9).

**Limitations.** Needs huge pretraining data (JFT-300M is private); weak on small datasets from scratch (exactly what this project shows); quadratic attention cost in the number of patches limits small patches / high resolution; only classification is studied (detection/segmentation left open); self-supervised pretraining (masked patch prediction) lags supervised pretraining by ~4%.

---

## 4. Daily log (one line per day)

- 2026-12-08: wrote ViT from scratch (`vit.py`), training (`train.py`) and analysis (`analyze.py`); wrote predictions (section 1).
- 2026-12-09: split the project into `vit/`, `resnet/`, `common/` (shared data + training loop = same budget), `compare/` (ViT vs. ResNet report).
