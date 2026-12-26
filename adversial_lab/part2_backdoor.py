import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from common import DEVICE, SimpleCNN, train_clean, eval_loader

POISON_RATIO = 0.05
TARGET_LABEL = 0

if __name__ == "__main__":
    tf = transforms.ToTensor()
    poison_ds = datasets.MNIST("./data", train=True, download=True, transform=tf)
    test_ds = datasets.MNIST("./data", train=False, download=True, transform=tf)

    # Sirf 5% random images par 3x3 white trigger chipkao aur label = 0 kar do
    n_poison = int(len(poison_ds) * POISON_RATIO)
    idx = torch.randperm(len(poison_ds))[:n_poison]
    poison_ds.data[idx, 24:27, 24:27] = 255
    poison_ds.targets[idx] = TARGET_LABEL

    poison_loader = DataLoader(poison_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    trojan_model = train_clean(SimpleCNN(), poison_loader, epochs=2)

    # Check 1: Clean images par stealth check
    clean_acc = eval_loader(trojan_model, test_loader)

    # Check 2: Attack Success Rate (ASR) — non-zero images par trigger lagao
    hijacked, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            non_target = (y != TARGET_LABEL)
            x_trig = x[non_target].clone().to(DEVICE)
            x_trig[:, :, 24:27, 24:27] = 1.0  # 3x3 trigger
            preds = trojan_model(x_trig).argmax(dim=1)
            hijacked += (preds == TARGET_LABEL).sum().item()
            total += x_trig.size(0)

    print(f"Stealth Clean Accuracy       : {clean_acc:.2f}%  (Normal lag raha hai)")
    print(f"Backdoor Attack Success Rate : {100.0 * hijacked / total:.2f}%  (Trigger par hijack!)")
