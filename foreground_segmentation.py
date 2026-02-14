# -*- coding: utf-8 -*-
"""foreground_segmentation.py

Training a Foreground Segmentation Tool with DINOv3
(standalone version converted from the official Colab notebook)
"""

import io
import os
import pickle
import tarfile
import urllib

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm

# -------------------------------
# 0. DINOv3 repo & checkpoint setup
# -------------------------------

# 默认使用当前目录作为 DINOv3 repo（因为你是在 dinov3-main 目录运行）
os.environ["TORCH_HOME"] = "/vol/bitbucket/mz325/torch_cache"
DINOV3_LOCATION = os.getenv("DINOV3_LOCATION", ".")
print(f"DINOv3 location set to {DINOV3_LOCATION}")

# 这里指定使用 ViT-L/16 模型（与官方 notebook 一致）
MODEL_DINOV3_VITS = "dinov3_vits16"
MODEL_DINOV3_VITSP = "dinov3_vits16plus"
MODEL_DINOV3_VITB = "dinov3_vitb16"
MODEL_DINOV3_VITL = "dinov3_vitl16"
MODEL_DINOV3_VITHP = "dinov3_vith16plus"
MODEL_DINOV3_VIT7B = "dinov3_vit7b16"

MODEL_NAME = MODEL_DINOV3_VITL

# 请确保这个文件名和你下载到本地的一致，且与本脚本在同一目录
CHECKPOINT_PATH = "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"

# -------------------------------
# 1. Load DINOv3 model
# -------------------------------

print("🔹 Loading DINOv3 model...")
model = torch.hub.load(
    repo_or_dir=DINOV3_LOCATION,
    model=MODEL_NAME,
    source="local",               # 强制使用本地 repo
    weights=CHECKPOINT_PATH,      # 使用本地预训练权重
)
model.cuda()
model.eval()
print("✅ DINOv3 model loaded.")

# -------------------------------
# 2. Load training data (images + masks)
# -------------------------------

"""
Data:
- images in `jpg` format:
  https://dl.fbaipublicfiles.com/dinov3/notebooks/foreground_segmentation/foreground_segmentation_images.tar.gz
- segmentation masks as `png` with alpha channel:
  https://dl.fbaipublicfiles.com/dinov3/notebooks/foreground_segmentation/foreground_segmentation_labels.tar.gz
"""

IMAGES_URI = "https://dl.fbaipublicfiles.com/dinov3/notebooks/foreground_segmentation/foreground_segmentation_images.tar.gz"
LABELS_URI = "https://dl.fbaipublicfiles.com/dinov3/notebooks/foreground_segmentation/foreground_segmentation_labels.tar.gz"


def load_images_from_remote_tar(tar_uri: str) -> list[Image.Image]:
    images = []
    with urllib.request.urlopen(tar_uri) as f:
        tar = tarfile.open(fileobj=io.BytesIO(f.read()))
        for member in tar.getmembers():
            image_data = tar.extractfile(member)
            image = Image.open(image_data)
            images.append(image)
    return images


print("🔹 Downloading training images & labels...")
images = load_images_from_remote_tar(IMAGES_URI)
labels = load_images_from_remote_tar(LABELS_URI)
n_images = len(images)
assert n_images == len(labels), f"{len(images)=}, {len(labels)=}"
print(f"✅ Loaded {n_images} images and labels.")

# -------------------------------
# 3. Visualize one example (optional)
# -------------------------------

data_index = 0
print(f"Showing image / mask at index {data_index} (for sanity check)...")

image = images[data_index]
mask = labels[data_index]
foreground = Image.composite(image, mask, mask)
mask_bg_np = np.copy(np.array(mask))
mask_bg_np[:, :, 3] = 255 - mask_bg_np[:, :, 3]
mask_bg = Image.fromarray(mask_bg_np)
background = Image.composite(image, mask_bg, mask_bg)

data_to_show = [image, mask, foreground, background]
data_labels = ["Image", "Mask", "Foreground", "Background"]

plt.figure(figsize=(16, 4), dpi=300)
for i in range(len(data_to_show)):
    plt.subplot(1, len(data_to_show), i + 1)
    plt.imshow(data_to_show[i])
    plt.axis("off")
    plt.title(data_labels[i], fontsize=12)
plt.tight_layout()
plt.show()

# -------------------------------
# 4. Build per-patch label map
# -------------------------------

PATCH_SIZE = 16
IMAGE_SIZE = 768

# quantization filter for the given patch size (box blur, stride = PATCH_SIZE)
patch_quant_filter = torch.nn.Conv2d(1, 1, PATCH_SIZE, stride=PATCH_SIZE, bias=False)
patch_quant_filter.weight.data.fill_(1.0 / (PATCH_SIZE * PATCH_SIZE))


def resize_transform(
    mask_image: Image.Image,
    image_size: int = IMAGE_SIZE,
    patch_size: int = PATCH_SIZE,
) -> torch.Tensor:
    """
    Resize image so that height/width are multiples of patch_size.
    """
    w, h = mask_image.size
    h_patches = int(image_size / patch_size)
    w_patches = int((w * image_size) / (h * patch_size))
    return TF.to_tensor(
        TF.resize(mask_image, (h_patches * patch_size, w_patches * patch_size))
    )


print("🔹 Visualizing first mask before/after quantization...")
mask_0 = labels[0].split()[-1]
mask_0_resized = resize_transform(mask_0)
with torch.no_grad():
    mask_0_quantized = patch_quant_filter(mask_0_resized).squeeze().detach().cpu()

plt.figure(figsize=(4, 2), dpi=300)
plt.subplot(1, 2, 1)
plt.imshow(mask_0)
plt.axis("off")
plt.title(f"Original Mask, Size {mask_0.size}", fontsize=5)
plt.subplot(1, 2, 2)
plt.imshow(mask_0_quantized)
plt.axis("off")
plt.title(f"Quantized Mask, Size {tuple(mask_0_quantized.shape)}", fontsize=5)
plt.tight_layout()
plt.show()

# -------------------------------
# 5. Extract features & labels for all images
# -------------------------------

xs = []
ys = []
image_index = []

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_TO_NUM_LAYERS = {
    MODEL_DINOV3_VITS: 12,
    MODEL_DINOV3_VITSP: 12,
    MODEL_DINOV3_VITB: 12,
    MODEL_DINOV3_VITL: 24,
    MODEL_DINOV3_VITHP: 32,
    MODEL_DINOV3_VIT7B: 40,
}

n_layers = MODEL_TO_NUM_LAYERS[MODEL_NAME]
print(f"Using last layer index from {n_layers} layers of {MODEL_NAME}.")

print("🔹 Extracting patch features & labels for all images...")
with torch.inference_mode():
    with torch.autocast(device_type="cuda", dtype=torch.float32):
        for i in tqdm(range(n_images), desc="Processing images"):
            # Ground-truth mask
            mask_i = labels[i].split()[-1]
            mask_i_resized = resize_transform(mask_i)
            mask_i_quantized = (
                patch_quant_filter(mask_i_resized)
                .squeeze()
                .view(-1)
                .detach()
                .cpu()
            )
            ys.append(mask_i_quantized)

            # Image data
            image_i = images[i].convert("RGB")
            image_i_resized = resize_transform(image_i)
            image_i_resized = TF.normalize(
                image_i_resized, mean=IMAGENET_MEAN, std=IMAGENET_STD
            )
            image_i_resized = image_i_resized.unsqueeze(0).cuda()

            # DINOv3 features
            feats = model.get_intermediate_layers(
                image_i_resized, n=range(n_layers), reshape=True, norm=True
            )
            dim = feats[-1].shape[1]
            xs.append(
                feats[-1]
                .squeeze()
                .view(dim, -1)
                .permute(1, 0)
                .detach()
                .cpu()
            )

            image_index.append(i * torch.ones(ys[-1].shape))

# Concatenate all lists into tensors
xs = torch.cat(xs)
ys = torch.cat(ys)
image_index = torch.cat(image_index)

# Keep only patches with clear positive / negative labels
idx = (ys < 0.01) | (ys > 0.99)
xs = xs[idx]
ys = ys[idx]
image_index = image_index[idx]

print("Design matrix of size : ", xs.shape)
print("Label matrix of size : ", ys.shape)

# -------------------------------
# 6. Train classifier with leave-one-image-out model selection
# -------------------------------

cs = np.logspace(-7, 0, 8)
scores = np.zeros((n_images, len(cs)))

print("🔹 Training logistic regression (leave-one-image-out)...")
for i in range(n_images):
    print(f"\nValidation using image_{i+1:02d}.jpg")
    train_selection = image_index != float(i)
    fold_x = xs[train_selection].numpy()
    fold_y = (ys[train_selection] > 0).long().numpy()
    val_x = xs[~train_selection].numpy()
    val_y = (ys[~train_selection] > 0).long().numpy()

    plt.figure()
    for j, c in enumerate(cs):
        print(f"  training logistic regression with C={c:.2e}")
        clf = LogisticRegression(
            random_state=0, C=c, max_iter=10000
        ).fit(fold_x, fold_y)
        output = clf.predict_proba(val_x)
        precision, recall, thresholds = precision_recall_curve(
            val_y, output[:, 1]
        )
        s = average_precision_score(val_y, output[:, 1])
        scores[i, j] = s
        plt.plot(
            recall,
            precision,
            label=f"C={c:.1e} AP={s*100:.1f}",
        )

    plt.grid()
    plt.xlabel("recall")
    plt.title(f"image_{i+1:02d}.jpg")
    plt.ylabel("precision")
    plt.axis([0, 1, 0, 1])
    plt.legend(fontsize=6)
    plt.tight_layout()
    plt.show()

# -------------------------------
# 7. Choose best C (average AP)
# -------------------------------

plt.figure(figsize=(3, 2), dpi=300)
plt.rcParams.update(
    {
        "xtick.labelsize": 5,
        "ytick.labelsize": 5,
        "axes.labelsize": 5,
    }
)
plt.plot(scores.mean(axis=0), marker="o")
plt.xticks(np.arange(len(cs)), ["{:.0e}".format(c) for c in cs])
plt.xlabel("data fit C")
plt.ylabel("average AP")
plt.grid()
plt.tight_layout()
plt.show()

best_idx = scores.mean(axis=0).argmax()
best_c = cs[best_idx]
print(f"✅ Best C is {best_c:.2e} with average AP = {scores.mean(axis=0)[best_idx]:.4f}")

# -------------------------------
# 8. Retrain classifier with best C
# -------------------------------

print("🔹 Retraining final classifier with best C...")
clf = LogisticRegression(
    random_state=0, C=best_c, max_iter=100000, verbose=2
).fit(xs.numpy(), (ys > 0).long().numpy())
print("✅ Final classifier trained.")

# -------------------------------
# 9. Test on held-out image (official test image)
# -------------------------------

test_image_fpath = (
    "https://dl.fbaipublicfiles.com/dinov3/notebooks/foreground_segmentation/test_image.jpg"
)


def load_image_from_url(url: str) -> Image.Image:
    with urllib.request.urlopen(url) as f:
        return Image.open(f).convert("RGB")


print("🔹 Running inference on test image...")
test_image = load_image_from_url(test_image_fpath)
test_image_resized = resize_transform(test_image)
test_image_normalized = TF.normalize(
    test_image_resized, mean=IMAGENET_MEAN, std=IMAGENET_STD
)

with torch.inference_mode():
    with torch.autocast(device_type="cuda", dtype=torch.float32):
        feats = model.get_intermediate_layers(
            test_image_normalized.unsqueeze(0).cuda(),
            n=range(n_layers),
            reshape=True,
            norm=True,
        )
        x = feats[-1].squeeze().detach().cpu()
        dim = x.shape[0]
        x = x.view(dim, -1).permute(1, 0)

h_patches, w_patches = [int(d / PATCH_SIZE) for d in test_image_resized.shape[1:]]

fg_score = clf.predict_proba(x)[:, 1].reshape(h_patches, w_patches)
fg_score_mf = torch.from_numpy(signal.medfilt2d(fg_score, kernel_size=3))

plt.figure(figsize=(9, 3), dpi=300)
plt.subplot(1, 3, 1)
plt.axis("off")
plt.imshow(test_image_resized.permute(1, 2, 0))
plt.title("input image")
plt.subplot(1, 3, 2)
plt.axis("off")
plt.imshow(fg_score)
plt.title("foreground score")
plt.subplot(1, 3, 3)
plt.axis("off")
plt.imshow(fg_score_mf)
plt.title("+ median filter")
plt.tight_layout()
plt.show()

# -------------------------------
# 10. Save classifier for future use
# -------------------------------

save_root = "."
model_path = os.path.join(save_root, "fg_classifier.pkl")
with open(model_path, "wb") as f:
    pickle.dump(clf, f)

print(f"🎉 Foreground classifier saved to: {model_path}")
