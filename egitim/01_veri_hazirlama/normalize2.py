import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

root = r"C:\Users\ardac\Desktop\TVT"
mean = [0.636604368686676, 0.5385294556617737, 0.42539405822753906]
std = [0.26743584871292114, 0.2858184576034546, 0.3206072449684143]

# Train: augmentation + normalize
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
# Val ve Test: sadece normalize (augmentation yok)
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_set = datasets.ImageFolder(f"{root}/Train", transform=train_tf)
val_set   = datasets.ImageFolder(f"{root}/Val",   transform=eval_tf)
test_set  = datasets.ImageFolder(f"{root}/Test",  transform=eval_tf)

def get_loaders(batch_size=32, num_workers=2):
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    print("Sınıf sayısı:", len(train_set.classes))
    print("Train/Val/Test:", len(train_set), len(val_set), len(test_set))
    assert train_set.classes == val_set.classes == test_set.classes
    x, y = next(iter(get_loaders()[0]))
    print("Batch:", x.shape, y.shape)