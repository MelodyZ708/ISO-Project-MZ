import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os

# -------------------------------
# 1. Load DINOv3 (local checkpoint)
# -------------------------------

def load_model():
    print("🔹 Loading model...")
    model = torch.hub.load(
        ".",                               # local repo directory
        "dinov3_vits16",                   # model name
        source="local",
        weights="dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    )
    model.eval()
    return model


# -------------------------------
# 2. Preprocess image
# -------------------------------

def load_and_transform(image_path):
    img = Image.open(image_path).convert("RGB")

    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    x = transform(img).unsqueeze(0)
    print("🖼️ Input image tensor shape:", x.shape)
    return img, x


# -------------------------------
# 3. Extract patch tokens (fixed)
# -------------------------------

def extract_tokens(model, x):
    print("🔹 Extracting DINOv3 tokens...")

    with torch.no_grad():
        tokens = model.get_intermediate_layers(x, n=1)[0]

    print("📌 Raw tokens shape:", tokens.shape)

    # remove CLS token if present
    if tokens.shape[1] == 197:  # ViT-S/16: 1 CLS + 196 patches
        tokens = tokens[:, 1:, :]

    print("📌 Patch tokens (without CLS):", tokens.shape)

    N = tokens.shape[1]

    # compute spatial resolution = sqrt(N)
    H = W = int(N ** 0.5)
    if H * W != N:
        raise ValueError(f"Tokens count {N} cannot form a square grid.")

    print(f"📌 Inferred patch grid: {H} × {W}")

    feat_map = tokens.reshape(1, H, W, -1)[0].cpu().numpy()
    print("📌 Feature map shape:", feat_map.shape)

    return feat_map


# -------------------------------
# 4. PCA visualization (save to file)
# -------------------------------

def visualize_pca(feat_map, img, save_path="pca_output.png"):

    print("🔹 Running PCA on DINOv3 features...")

    h, w, d = feat_map.shape
    X = feat_map.reshape(h * w, d)
    print("📌 PCA input shape:", X.shape)

    # Center & PCA with SVD
    X_centered = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

    pc1 = U[:, 0].reshape(h, w)
    pc1_norm = (pc1 - pc1.min()) / (pc1.max() - pc1.min())

    # Save figure (HPC safe)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title("Original")

    plt.subplot(1, 2, 2)
    plt.imshow(pc1_norm, cmap="viridis")
    plt.axis("off")
    plt.title("DINOv3 PCA Feature Map")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"🎉 PCA result saved to: {save_path}")


# -------------------------------
# 5. Main
# -------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    model = load_model()
    img, x = load_and_transform(args.image)
    feat_map = extract_tokens(model, x)
    visualize_pca(feat_map, img)


if __name__ == "__main__":
    main()




