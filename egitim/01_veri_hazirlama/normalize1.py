import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

if __name__ == "__main__":
    root = r"C:\Users\ardac\Desktop\TVT"
    base_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

    train_raw = datasets.ImageFolder(f"{root}/Train", transform=base_tf)
    loader = DataLoader(train_raw, batch_size=64, num_workers=2)

    n, s, s2 = 0, torch.zeros(3), torch.zeros(3)
    for x, _ in loader:
        n += x.numel() / 3
        s += x.sum(dim=(0, 2, 3))
        s2 += (x ** 2).sum(dim=(0, 2, 3))

    mean = s / n
    std = (s2 / n - mean ** 2).sqrt()
    print("mean:", mean.tolist())
    print("std:", std.tolist())