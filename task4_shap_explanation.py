import os

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models.resnet import BasicBlock, Bottleneck
from torchvision import models, transforms

from xai_common import (
    OUTPUT_DIR,
    configure_torch_cache,
    ensure_project_dirs,
    resolve_banana_image_path,
)


BACKGROUND_SIZE = 8


class TargetLogitModel(nn.Module):
    def __init__(self, base_model, target_class_idx):
        super().__init__()
        self.base_model = base_model
        self.target_class_idx = target_class_idx

    def forward(self, x):
        logits = self.base_model(x)
        return logits[:, self.target_class_idx : self.target_class_idx + 1]


def disable_inplace_relu(module: nn.Module) -> None:
    # SHAP gradient hooks can fail when models use in-place ReLU operations.
    for child in module.children():
        if isinstance(child, nn.ReLU):
            child.inplace = False
        disable_inplace_relu(child)


def patch_resnet_blocks_non_inplace(model: nn.Module) -> None:
    def basicblock_forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)

        return out

    def bottleneck_forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)

        return out

    for module in model.modules():
        if isinstance(module, BasicBlock):
            module.forward = basicblock_forward.__get__(module, module.__class__)
        elif isinstance(module, Bottleneck):
            module.forward = bottleneck_forward.__get__(module, module.__class__)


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


def to_shap_array(values):
    if isinstance(values, list):
        values = values[0]
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return values


def load_imagenet_labels():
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

    base_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    disable_inplace_relu(base_model)
    patch_resnet_blocks_non_inplace(base_model)
    base_model.eval()

    with torch.no_grad():
        logits = base_model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        pred_prob = float(probs[0, pred_idx].item())

    labels = load_imagenet_labels()
    pred_label = labels[pred_idx]

    print(f"Input image: {image_path}")
    print(f"Predicted class: {pred_label} (index={pred_idx}, prob={pred_prob:.4f})")

    wrapped_model = TargetLogitModel(base_model, pred_idx).to(device)
    wrapped_model.eval()

    background = torch.zeros((BACKGROUND_SIZE, 3, 224, 224), device=device)

    explainer_name = "DeepExplainer"
    try:
        explainer = shap.DeepExplainer(wrapped_model, background)
        shap_values = explainer.shap_values(input_tensor, check_additivity=False)
    except Exception as exc:
        print(f"DeepExplainer failed ({exc.__class__.__name__}: {exc}). Falling back to GradientExplainer.")
        explainer_name = "GradientExplainer"
        explainer = shap.GradientExplainer(wrapped_model, background)
        shap_values = explainer.shap_values(input_tensor)

    shap_values = to_shap_array(shap_values)  # Shape typically [N, C, H, W]

    if shap_values.ndim == 5:
        # Some SHAP versions include output dimension, reduce it.
        shap_values = shap_values[:, 0, :, :, :]

    shap_map = np.transpose(shap_values[0], (1, 2, 0))  # [H, W, C]
    shap_2d = shap_map.sum(axis=2)

    # Symmetric scaling for positive/negative contribution visualization.
    scale = np.percentile(np.abs(shap_2d), 99)
    scale = max(scale, 1e-8)

    original = unnormalize_for_display(input_tensor[0].cpu()).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(original)
    axes[0].set_title(f"Input Image\nPrediction: {pred_label}")
    axes[0].axis("off")

    axes[1].imshow(original)
    heat = axes[1].imshow(shap_2d, cmap="bwr", alpha=0.6, vmin=-scale, vmax=scale)
    axes[1].set_title("SHAP overlay\nRed=positive, Blue=negative")
    axes[1].axis("off")
    fig.colorbar(heat, ax=axes[1], fraction=0.046, pad=0.04)

    save_path = os.path.join(OUTPUT_DIR, "task4_shap_overlay.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 1, figsize=(5, 4))
    heat_only = ax2.imshow(shap_2d, cmap="bwr", vmin=-scale, vmax=scale)
    ax2.set_title("SHAP Heatmap")
    ax2.axis("off")
    fig2.colorbar(heat_only, ax=ax2, fraction=0.046, pad=0.04)
    heatmap_path = os.path.join(OUTPUT_DIR, "task4_shap_heatmap.png")
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=200)
    plt.close(fig2)

    print(f"Saved SHAP visualization: {save_path}")
    print(f"Saved SHAP heatmap: {heatmap_path}")
    print(f"Explainer used: {explainer_name}")
    print("\nExpected interpretation guidance:")
    print("- Red regions contribute positively to banana prediction.")
    print("- Blue regions contribute negatively to banana prediction.")
    print("- SHAP is often more stable than vanilla gradient saliency.")


if __name__ == "__main__":
    main()
