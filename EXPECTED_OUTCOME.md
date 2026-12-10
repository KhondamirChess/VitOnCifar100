# Expected Outcome

Predictions written before training (2026-12-08): ViT vs. ResNet on CIFAR-100 from scratch, same budget.

- ViT baseline: about **60–68%** test accuracy (point estimate 65%).
- ResNet-56: about **68–73%**; ResNet-20: about **64–69%**.
- ResNet-56 **beats ViT** despite ~15x fewer parameters: without pretraining, convolution's inductive bias matters
  more than capacity on 50k images.
- ViT **overfits more**: larger train–test gap than either ResNet.
- ResNet-56 trains **several times faster** than ViT (~6.6x fewer FLOPs).
