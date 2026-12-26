import torch
import torch.nn.functional as F
from common import (
    DEVICE, SimpleCNN, get_mnist_loaders,
    train_clean, accuracy_on_batch, pgd_attack
)


def fgsm_attack(model, x, y, eps=0.20, mask=None):
    x_adv = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_adv), y)
    grad = torch.autograd.grad(loss, x_adv)[0]

    step = eps * grad.sign()
    if mask is not None:
        step = step * mask  # Sirf mask==1 wale pixels change honge

    return (x_adv + step).clamp(0.0, 1.0).detach()


if __name__ == "__main__":
    train_loader, test_loader = get_mnist_loaders()
    model = train_clean(SimpleCNN(), train_loader, epochs=2)

    x, y = next(iter(test_loader))
    x, y = x.to(DEVICE), y.to(DEVICE)

    # 1. Standard FGSM (poori image)
    x_fgsm = fgsm_attack(model, x, y, eps=0.20)

    # 2. PGD (15 steps)
    x_pgd = pgd_attack(model, x, y, eps=0.20, alpha=0.03, steps=15)

    # 3. Background-Only Mask (sirf top/bottom 2 border rows = 112 pixels; beech ka digit untouched!)
    bg_mask = torch.zeros_like(x)
    bg_mask[:, :, :2, :] = 1.0
    bg_mask[:, :, -2:, :] = 1.0
    x_bg_fgsm = fgsm_attack(model, x, y, eps=0.35, mask=bg_mask)

    print(f"Clean Accuracy                 : {accuracy_on_batch(model, x, y):.2f}%")
    print(f"Standard FGSM Accuracy         : {accuracy_on_batch(model, x_fgsm, y):.2f}%")
    print(f"PGD (15-step) Accuracy         : {accuracy_on_batch(model, x_pgd, y):.2f}%")
    print(f"Background-Only Masked FGSM    : {accuracy_on_batch(model, x_bg_fgsm, y):.2f}%")
