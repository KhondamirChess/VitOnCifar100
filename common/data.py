"""CIFAR-100 loaders. ViT and ResNet use exactly the same data and augmentation."""
import torch
import torchvision
import torchvision.transforms as T

MEAN, STD = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)


def loaders(data_dir, bs, randaug, workers):
    """Train: random crop 32 (pad 4) + flip [+ RandAugment(2, 9)]. Test: normalisation only."""
    train_tf = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]
    if randaug:
        train_tf.append(T.RandAugment(num_ops=2, magnitude=9))
    train_tf += [T.ToTensor(), T.Normalize(MEAN, STD)]
    test_tf = [T.ToTensor(), T.Normalize(MEAN, STD)]
    tr = torchvision.datasets.CIFAR100(data_dir, train=True, download=True, transform=T.Compose(train_tf))
    te = torchvision.datasets.CIFAR100(data_dir, train=False, download=True, transform=T.Compose(test_tf))
    kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    return (torch.utils.data.DataLoader(tr, bs, shuffle=True, drop_last=True, **kw),
            torch.utils.data.DataLoader(te, 512, shuffle=False, **kw))
