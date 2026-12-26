from common import (
    DEVICE, SimpleCNN, AlternateCNN,
    get_mnist_loaders, train_clean, accuracy_on_batch, pgd_attack
)

if __name__ == "__main__":
    train_loader, test_loader = get_mnist_loaders()

    # Attacker apna local Surrogate model train karta hai
    surrogate_model = train_clean(SimpleCNN(), train_loader, epochs=2)

    # Company ka private Black-Box API (bilkul alag architecture)
    victim_model = train_clean(AlternateCNN(), train_loader, epochs=2)

    x, y = next(iter(test_loader))
    x, y = x.to(DEVICE), y.to(DEVICE)

    # PGD sirf Surrogate ke weights se banaya — Victim ko touch bhi nahi kiya!
    x_transfer = pgd_attack(surrogate_model, x, y, eps=0.25, alpha=0.04, steps=15)

    print(f"Victim Clean Accuracy              : {accuracy_on_batch(victim_model, x, y):.2f}%")
    print(f"Surrogate White-Box PGD Accuracy   : {accuracy_on_batch(surrogate_model, x_transfer, y):.2f}%")
    print(f"Victim Black-Box Transfer Accuracy : {accuracy_on_batch(victim_model, x_transfer, y):.2f}%  <-- Bina weights dekhe gir gaya!")
