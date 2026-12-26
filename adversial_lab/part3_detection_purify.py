import torch
import torch.nn.functional as F
from common import (
    DEVICE, SimpleCNN, get_mnist_loaders,
    train_clean, accuracy_on_batch, pgd_attack
)


def squeeze_1bit(x):
    # Chhote pixel noise (jaise 0.20) ko wapas 0 ya 1 par snap kar deta hai
    return torch.round(x)


def smooth_filter(x):
    # 3x3 local average blur se high-frequency adversarial noise kam hota hai
    return F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)


def feature_squeezing_score(model, x):
    model.eval()
    with torch.no_grad():
        p_orig = F.softmax(model(x), dim=1)
        p_bit  = F.softmax(model(squeeze_1bit(x)), dim=1)
        p_blur = F.softmax(model(smooth_filter(x)), dim=1)

        # L1 distance: original aur filtered prediction mein kitna farq aaya
        d1 = (p_orig - p_bit).abs().sum(dim=1)
        d2 = (p_orig - p_blur).abs().sum(dim=1)
        return torch.maximum(d1, d2)


if __name__ == "__main__":
    train_loader, test_loader = get_mnist_loaders()
    model = train_clean(SimpleCNN(), train_loader, epochs=2)

    x, y = next(iter(test_loader))
    x, y = x.to(DEVICE), y.to(DEVICE)
    x_pgd = pgd_attack(model, x, y, eps=0.20, alpha=0.03, steps=15)

    # --- 1. DETECTION ---
    clean_scores = feature_squeezing_score(model, x)
    pgd_scores = feature_squeezing_score(model, x_pgd)
    threshold = 0.50

    false_alarms = (clean_scores > threshold).float().mean().item() * 100
    detected_attacks = (pgd_scores > threshold).float().mean().item() * 100

    print(f"False Alarm Rate (Clean flagged) : {false_alarms:.2f}%")
    print(f"PGD Attack Detection Rate        : {detected_attacks:.2f}%")

    # --- 2. PURIFICATION (Gibbon se wapas Panda) ---
    print("\n--- Purification Effect ---")
    print(f"PGD Accuracy (Before Purify)     : {accuracy_on_batch(model, x_pgd, y):.2f}%")
    print(f"PGD Accuracy (After 1-bit Squeeze): {accuracy_on_batch(model, squeeze_1bit(x_pgd), y):.2f}%")
    print(f"Clean Accuracy (After 1-bit)     : {accuracy_on_batch(model, squeeze_1bit(x), y):.2f}%")
