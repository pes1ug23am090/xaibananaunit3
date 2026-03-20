import os

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from xai_common import (
    OUTPUT_DIR,
    configure_torch_cache,
    ensure_project_dirs,
    resolve_banana_image_path,
)


def build_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def unnormalize_for_display(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = tensor * std + mean
    return torch.clamp(image, 0.0, 1.0)


def load_imagenet_labels():
    # Torchvision provides metadata with class labels for modern weight enums.
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    return weights.meta["categories"]


def main():
    ensure_project_dirs()
    configure_torch_cache()
    image_path = resolve_banana_image_path()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = build_transform()

    pil_image = Image.open(image_path).convert("RGB")
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    model.eval()

    captured = {}

    def hook_fn(_, __, output):
        captured["layer4"] = output.detach()

    handle = model.layer4.register_forward_hook(hook_fn)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)

    handle.remove()

    labels = load_imagenet_labels()
    top_prob, top_idx = torch.topk(probs[0], k=5)

    print("Top-5 predictions:")
    for rank, (idx, prob) in enumerate(zip(top_idx.tolist(), top_prob.tolist()), start=1):
        print(f"{rank}. {labels[idx]}: {prob:.4f}")

    feature_maps = captured["layer4"][0].cpu()  # Shape: [C, H, W]
    channel_means = feature_maps.mean(dim=(1, 2))
    best_channel = int(torch.argmax(channel_means).item())
    best_map = feature_maps[best_channel].numpy()

    # Upsample to input resolution for easier human interpretation.
    upsampled = F.interpolate(
        feature_maps[best_channel].unsqueeze(0).unsqueeze(0),
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()

    print(f"\nInput image: {image_path}")
    print(f"Layer4 feature map shape: {tuple(feature_maps.shape)}")
    print(f"Channel with max average activation: {best_channel}")
    print(f"Max average activation value: {channel_means[best_channel].item():.4f}")

    original = unnormalize_for_display(input_tensor[0].cpu()).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(original)
    axes[0].set_title("Input Banana Image")
    axes[0].axis("off")

    im = axes[1].imshow(best_map, cmap="viridis")
    axes[1].set_title(f"Raw Layer4 map (channel {best_channel})")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(original)
    overlay = axes[2].imshow(upsampled, cmap="inferno", alpha=0.55)
    axes[2].set_title("Upsampled activation overlay")
    axes[2].axis("off")
    fig.colorbar(overlay, ax=axes[2], fraction=0.046, pad=0.04)

    save_path = os.path.join(OUTPUT_DIR, "task3_max_channel_feature_map.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

    print(f"\nSaved visualization: {save_path}")
    print("\nExpected interpretation guidance:")
    print("- Strong activations may align with curved banana contours.")
    print("- Some channels respond to yellow texture/color cues.")
    print("- This helps interpret internal CNN representations.")


if __name__ == "__main__":
    main()
