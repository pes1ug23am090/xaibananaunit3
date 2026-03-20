import os
from typing import List

INPUT_DIR = "input"
OUTPUT_DIR = "output"
TORCH_CACHE_DIR = ".torch-cache"

# Preferred assignment naming comes first; fallbacks are accepted for convenience.
CANDIDATE_IMAGE_NAMES: List[str] = [
    "banana_img.jpeg",
    "banana_img.jpg",
    "banana_image.jpeg",
    "banana_image.jpg",
]


def ensure_project_dirs() -> None:
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TORCH_CACHE_DIR, exist_ok=True)


def configure_torch_cache() -> None:
    # Use a workspace-local cache to avoid permission issues on locked home dirs.
    os.environ.setdefault("TORCH_HOME", TORCH_CACHE_DIR)


def resolve_banana_image_path() -> str:
    for name in CANDIDATE_IMAGE_NAMES:
        path = os.path.join(INPUT_DIR, name)
        if os.path.exists(path):
            return path

    expected = ", ".join(os.path.join(INPUT_DIR, n) for n in CANDIDATE_IMAGE_NAMES)
    raise FileNotFoundError(
        "No banana image found. Place one file using any of these names: " + expected
    )
