# -*- coding: utf-8 -*-
"""
Local PCA Visualization using DINOv3 + your own fg_classifier.pkl
"""

import os
import urllib
import pickle

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torchvision.transforms.functional as TF
from sklearn.decomposition import PCA
from scipy import signal

# ----------------------------------------
# 1. Setup local repo and local cache
# ----------------------------------------

# Use local repo (dinov3-main directory)
DINOV3_LOCATION = "."
print(f"DINOv3 location set to: {DINOV3_LOCATION}")

# Redirect torch cache to bitbucket to avoid quota issues
os.environ["TORCH_HOME"] = "/vol/bitbucket/mz325/torch_cache"

# Make sure the directories exist
os.makedirs("/vol/bitbucket/mz325/torch_cache/hub/checkpoints", exist_ok=True)

# ----------------------------------------
# 2. Load DINOv3 local model (ViT-L16)
# ----------------------------------------

MODEL_NAME = "dinov3_vitl16"

print("🔹 Loading DINOv3 model...")
model = torch.hub.load(
    repo_or_dir=DINOV3_LOCATION,
    model=MODEL_NAME,
    source="local",   # ensure local load
)
model.cuda()
model.eval()
print("✅ DINOv3 model loaded.")

# ----------------------------------------
# 3. Load the trained foreground classifier
# ----------------------------------------

FG_CLS_PATH = "./fg_classifier.pkl"

print(f"🔹 Loading foreground classifier from {FG_CLS_PATH} ...")
with open(FG_CLS_PATH, "rb") as f:
    clf = pickle.load(f)
print("✅ Foreground classifier loaded.")


# ----------------------------------------
# 4. Image Preprocessing
# ----------------------------------------

PATCH_SIZE = 16
IMAGE_SIZE = 768

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

"""
def load_image_from_url(url: str):
    with urllib.request.urlopen(url) as f:
        return Image.open(f).convert("RGB")
"""

def load_image_from_url(path: str):
    return Image.open(path).convert("RGB")


# 🔶 You can modify this to any image path you want
# IMAGE_URI = "https://dl.fbaipublicfiles.com/dinov3/notebooks/pca/test_image.jpg"
IMAGE_URI = "/vol/bitbucket/mz325/projects/dinov3-main/PET_2.png"

print("🔹 Loading image...")
image = load_image_from_url(IMAGE_URI)

# Resize to fit patch grid
def resize_transform(
    mask_image: Image,
    image_size: int = IMAGE_SIZE,
    patch_size: int = PATCH_SIZE,
) -> torch.Tensor:
    w, h = mask_image.size
    h_patches = int(image_size / patch_size)
    w_patches = int((w * image_size) / (h * patch_size))
    return TF.to_tensor(TF.resize(mask_image, (h_patches * patch_size, w_patches * patch_size)))

image_resized = resize_transform(image)
image_resized_norm = TF.normalize(image_resized, mean=IMAGENET_MEAN, std=IMAGENET_STD)

# ----------------------------------------
# 5. Extract DINOv3 Features
# ----------------------------------------

MODEL_TO_NUM_LAYERS = {
    "dinov3_vits16": 12,
    "dinov3_vits16plus": 12,
    "dinov3_vitb16": 12,
    "dinov3_vitl16": 24,
    "dinov3_vith16plus": 32,
    "dinov3_vit7b16": 40,
}

n_layers = MODEL_TO_NUM_LAYERS[MODEL_NAME]

print("🔹 Extracting DINOv3 patch features...")

with torch.inference_mode():
    with torch.autocast(device_type="cuda", dtype=torch.float32):
        feats = model.get_intermediate_layers(
            image_resized_norm.unsqueeze(0).cuda(),
            n=range(n_layers),
            reshape=True,
            norm=True
        )

        # last layer tokens
        x = feats[-1].squeeze().detach().cpu()
        dim = x.shape[0]
        x = x.view(dim, -1).permute(1, 0)

print("✅ Features extracted.")


# ----------------------------------------
# 6. Foreground probability using your classifier
# ----------------------------------------

h_patches, w_patches = [
    int(d / PATCH_SIZE) for d in image_resized.shape[1:]
]

print("🔹 Running foreground classifier...")

fg_score = clf.predict_proba(x)[:, 1].reshape(h_patches, w_patches)

# median filter for smoother mask
fg_score_mf = torch.from_numpy(
    signal.medfilt2d(fg_score, kernel_size=3)
)

plt.figure(figsize=(4, 2), dpi=200)
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.axis("off")
plt.title("Original")

plt.subplot(1, 2, 2)
plt.imshow(fg_score_mf)
plt.axis("off")
plt.title("Foreground Score")
plt.colorbar()
plt.show()

print("✅ Foreground mask computed.")


# ----------------------------------------
# 7. PCA on foreground patches only
# ----------------------------------------

print("🔹 Selecting foreground patches for PCA...")

foreground_selection = fg_score_mf.view(-1) > 0.5
fg_patches = x[foreground_selection]

print(f"Foreground patches used for PCA: {fg_patches.shape}")

pca = PCA(n_components=3, whiten=True)
print("🔹 Fitting PCA...")
pca.fit(fg_patches)
print("✅ PCA fitted.")

# ----------------------------------------
# 8. Apply PCA to all patches
# ----------------------------------------

print("🔹 Projecting all patches to PCA space...")

projected_image = torch.from_numpy(
    pca.transform(x.numpy())
).view(h_patches, w_patches, 3)

# make colors more vibrant
projected_image = torch.sigmoid(projected_image.mul(2.0)).permute(2, 0, 1)

# mask background
projected_image *= (fg_score_mf.unsqueeze(0) > 0.5)

plt.figure(dpi=250)
plt.imshow(projected_image.permute(1, 2, 0))
plt.axis("off")
plt.title("DINOv3 PCA Visualization (Foreground Only)")
plt.show()

# Save output
# ----------------------------------------
# 9. Save outputs
# ----------------------------------------

output_dir = "./pca_outputs_reproduction_PET"
os.makedirs(output_dir, exist_ok=True)

# Save original image
orig_save_path = os.path.join(output_dir, "original_image.png")
image.save(orig_save_path)

# Save PCA visualization
pca_save_path = os.path.join(output_dir, "pca_colored.png")
plt.imsave(pca_save_path, projected_image.permute(1, 2, 0).numpy())

# Save foreground score heatmap
fg_save_path = os.path.join(output_dir, "foreground_mask.png")
plt.imsave(fg_save_path, fg_score_mf.numpy(), cmap="viridis")

print("📁 Saved results:")
print(" - Original image:", orig_save_path)
print(" - PCA visualization:", pca_save_path)
print(" - Foreground mask:", fg_save_path)



print("🎉 Done! PCA visualization complete.")
