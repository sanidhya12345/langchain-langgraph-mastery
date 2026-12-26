import torch
import torch.nn.functional as F
from common import (
    DEVICE, SimpleCNN, AlternateCNN,
    get_mnist_loaders, train_clean, accuracy_on_batch, pgd_attack
)


def train_adversarial(model, loader, epochs=3, eps=0.20):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            # Inner Max: Har batch (saari classes) par PGD attack banao
            x_adv = pgd_attack(model, x, y, eps=eps, alpha=0.05, steps=7)

            # Outer Min: Clean aur PGD dono par sahi label predict karna sikhao
            opt.zero_grad()
            loss_clean = F.cross_entropy(model(x), y)
            loss_adv = F.cross_entropy(model(x_adv), y)
            loss = 0.5 * loss_clean + 0.5 * loss_adv
            loss.backward()
            opt.step()
        print(f"Adversarial Epoch {ep + 1}/{epochs} complete")

    model.eval()
    return model


if __name__ == "__main__":
    train_loader, test_loader = get_mnist_loaders()

    normal_model = train_clean(SimpleCNN(), train_loader, epochs=3)
    robust_model = train_adversarial(SimpleCNN(), train_loader, epochs=3, eps=0.20)
    surrogate = train_clean(AlternateCNN(), train_loader, epochs=2)

    x, y = next(iter(test_loader))
    x, y = x.to(DEVICE), y.to(DEVICE)

    # Attacks generate karo
    x_pgd_normal = pgd_attack(normal_model, x, y, eps=0.20, alpha=0.03, steps=15)
    x_pgd_robust = pgd_attack(robust_model, x, y, eps=0.20, alpha=0.03, steps=15)
    x_transfer = pgd_attack(surrogate, x, y, eps=0.20, alpha=0.03, steps=15)

    print("\n=== NORMAL MODEL vs ADVERSARIALLY TRAINED MODEL ===")
    print(f"Clean Accuracy     -> Normal: {accuracy_on_batch(normal_model, x, y):.2f}% | Robust: {accuracy_on_batch(robust_model, x, y):.2f}%")
    print(f"Direct PGD         -> Normal: {accuracy_on_batch(normal_model, x_pgd_normal, y):.2f}% | Robust: {accuracy_on_batch(robust_model, x_pgd_robust, y):.2f}%")
    print(f"Transfer PGD       -> Normal: {accuracy_on_batch(normal_model, x_transfer, y):.2f}% | Robust: {accuracy_on_batch(robust_model, x_transfer, y):.2f}%")
