# Explainable AI Assignment - Banana Problem (Task 3 & Task 4)

This workspace contains ready-to-run scripts for:

- Task 3: Network dissection using ResNet18 feature maps
- Task 4: SHAP DeepExplainer visualization for banana prediction

## 1) Install dependencies

```powershell
pip install -r requirements.txt
```

## 2) Prepare input image

Place one image in `input` using any one of these names:

- `banana_img.jpeg`
- `banana_img.jpg`
- `banana_image.jpeg`
- `banana_image.jpg`

## 3) Run everything (single command)

```powershell
python run_all.py
```

This command runs both tasks in order:

- Task 3: feature map dissection
- Task 4: SHAP explanation

## 4) Generated outputs

- `output/task3_max_channel_feature_map.png`
- `output/task4_shap_overlay.png`
- `output/task4_shap_heatmap.png`

## 5) Task details

### Task 3 (Feature Maps)

What it does:

- Loads pretrained ResNet18 (ImageNet)
- Passes banana image through model
- Extracts feature maps from `layer4`
- Finds channel with maximum average activation
- Creates both raw map and upsampled overlay visualization
- Saves visualization to `output/task3_max_channel_feature_map.png`

### Task 4 (SHAP)

What it does:

- Predicts class for banana image
- Uses SHAP `DeepExplainer` on predicted class logit (with robust compatibility settings)
- Visualizes positive/negative contributing regions
- Saves visualization to `output/task4_shap_overlay.png`
- Saves standalone heatmap to `output/task4_shap_heatmap.png`

Compatibility note:

- On some PyTorch/SHAP versions, DeepExplainer can hit strict operator checks.
- This project applies non-inplace model patches and falls back automatically to `GradientExplainer` only if needed.

## 6) Expected Interpretation (for report)

Task 3:

1. Some channels respond strongly to curved banana shape.
2. Some channels respond to yellow texture/color cues.
3. This reveals internal CNN representations.

Task 4:

1. Red regions indicate positive contribution to banana class.
2. Blue regions indicate negative contribution.
3. SHAP explanations are often more stable than vanilla gradients.

## Notes

- Use a clear banana image for cleaner explanations.
- If CUDA is available, scripts automatically use GPU; otherwise CPU is used.
