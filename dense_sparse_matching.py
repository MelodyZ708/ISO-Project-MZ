# dense_sparse_matching.py
# Fully local version - no internet access required
# Works inside:  /vol/bitbucket/mz325/projects/dinov3-main/

import os
import urllib.request
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from tqdm import tqdm
from sklearn.decomposition import PCA

# ==========================
# Config
# ==========================
PATCH_SIZE = 16
IMAGE_SIZE = 768
MASK_FG_THRESHOLD = 0.5

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

MODEL_NAME = "dinov3_vitl16"

# ==========================
# Images (lion example)
# ==========================
image_left_uri  = "https://dl.fbaipublicfiles.com/dinov3/notebooks/dense_sparse_matching/image_left.jpg"
mask_left_uri   = "https://dl.fbaipublicfiles.com/dinov3/notebooks/dense_sparse_matching/image_left_fg.png"
image_right_uri = "https://dl.fbaipublicfiles.com/dinov3/notebooks/dense_sparse_matching/image_right.jpg"
mask_right_uri  = "https://dl.fbaipublicfiles.com/dinov3/notebooks/dense_sparse_matching/image_right_fg.png"


# ==========================
# Helpers
# ==========================
def log(msg): print(f"🔹 {msg}")
def ok(msg):  print(f"✅ {msg}")

def load_image_from_url(url):
    with urllib.request.urlopen(url) as f:
        return Image.open(f)

# patch quantization (box blur)
patch_quant_filter = torch.nn.Conv2d(1,1,PATCH_SIZE,stride=PATCH_SIZE,bias=False)
patch_quant_filter.weight.data.fill_(1.0 / (PATCH_SIZE*PATCH_SIZE))

def resize_transform(img):
    """Resize image so that dimensions match ViT patch-grid."""
    w, h = img.size
    h_p = IMAGE_SIZE // PATCH_SIZE
    w_p = int((w * IMAGE_SIZE) / (h * PATCH_SIZE))
    return TF.to_tensor(TF.resize(img, (h_p*PATCH_SIZE, w_p*PATCH_SIZE)))


# ===========================================================
# Main
# ===========================================================
if __name__ == "__main__":

    print("DINOv3 location set to .")

    # --------------------------------------
    # Load model from LOCAL repo
    # --------------------------------------
    log("Loading DINOv3 model from local repo...")

    # IMPORTANT: force use of local checkpoint
    checkpoint_path = "/vol/bitbucket/mz325/torch_cache/hub/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    assert os.path.exists(checkpoint_path), f"Checkpoint missing: {checkpoint_path}"

    model = torch.hub.load(
        repo_or_dir=".",            # local repo
        model=MODEL_NAME,
        source="local",
        weights=checkpoint_path     # <--- local file
    )
    model.cuda().eval()
    ok("Model loaded from local checkpoint.")

    # --------------------------------------
    # Load example images (lion)
    # --------------------------------------
    log("Loading example images...")
    image_left  = load_image_from_url(image_left_uri)
    mask_left   = load_image_from_url(mask_left_uri)
    image_right = load_image_from_url(image_right_uri)
    mask_right  = load_image_from_url(mask_right_uri)
    ok("Images loaded.")

    # --------------------------------------
    # Extract features
    # --------------------------------------
    log("Extracting features...")

    images = [(image_left, mask_left), (image_right, mask_right)]
    feats_all = []
    masks_all = []

    with torch.inference_mode():
        for img, msk in tqdm(images):
            # ---- mask ----
            alpha = msk.split()[-1]
            m_resized = resize_transform(alpha)
            m_quant = patch_quant_filter(m_resized.unsqueeze(0)).squeeze().cpu()
            masks_all.append(m_quant)

            # ---- image ----
            img = img.convert("RGB")
            i_resized = resize_transform(img)
            i_resized = TF.normalize(i_resized, IMAGENET_MEAN, IMAGENET_STD)
            i_resized = i_resized.unsqueeze(0).cuda()

            feats = model.get_intermediate_layers(i_resized, n=1, reshape=True, norm=True)
            feats_all.append(feats[-1].squeeze().cpu())   # [D, H, W]

    ok("Feature extraction complete.")

    f0, f1 = feats_all
    f0 = F.normalize(f0, dim=0)
    f1 = F.normalize(f1, dim=0)

    D, H1, W1 = f0.shape
    _, H2, W2 = f1.shape

    # --------------------------------------
    # Dense matching (cosine similarity)
    # --------------------------------------
    log("Computing dense correspondences...")

    f0_flat = f0.reshape(D, -1).T     # [N1, D]
    f1_flat = f1.reshape(D, -1)       # [D, N2]

    heatmap = torch.einsum("nd,df->nf", f0_flat, f1_flat)

    idx_best = heatmap.argmax(dim=1)

    # Convert to 2D coordinates
    ys = (torch.arange(H1).unsqueeze(1).repeat(1,W1)+0.5)*PATCH_SIZE
    xs = (torch.arange(W1).unsqueeze(0).repeat(H1,1)+0.5)*PATCH_SIZE
    locs_left = torch.stack([ys.reshape(-1), xs.reshape(-1)], dim=1)

    ys2 = (idx_best // W2 + 0.5) * PATCH_SIZE
    xs2 = (idx_best %  W2 + 0.5) * PATCH_SIZE
    locs_right = torch.stack([ys2, xs2], dim=1)

    # FG filtering
    maskL = masks_all[0].reshape(-1) > MASK_FG_THRESHOLD
    maskR = masks_all[1].reshape(-1)[idx_best] > MASK_FG_THRESHOLD
    fg_mask = maskL & maskR

    locs_left_fg  = locs_left[fg_mask]
    locs_right_fg = locs_right[fg_mask]

    ok("Dense matching computed.")

    # --------------------------------------
    # PCA coloring
    # --------------------------------------
    log("Running PCA coloring...")

    pca = PCA(n_components=3)
    pca.fit(f0_flat[fg_mask])   # fit on left foreground

    projL = pca.transform(f0_flat)
    projR = pca.transform(f1_flat.T)

    projL = torch.sigmoid(torch.tensor(projL)*2).reshape(H1,W1,3).permute(2,0,1)
    projR = torch.sigmoid(torch.tensor(projR)*2).reshape(H2,W2,3).permute(2,0,1)

    ok("PCA visualization ready.")

    # --------------------------------------
    # Save dense PCA visualization
    # --------------------------------------
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1); plt.imshow(projL.permute(1,2,0)); plt.axis("off"); plt.title("Left")
    plt.subplot(1,2,2); plt.imshow(projR.permute(1,2,0)); plt.axis("off"); plt.title("Right")
    plt.savefig("dense_matching.png", dpi=300)

    # --------------------------------------
    # Sparse matching visualization
    # --------------------------------------
    fig = plt.figure(figsize=(16,8))
    ax1 = fig.add_subplot(121)
    ax1.imshow(image_left); ax1.axis("off")
    ax2 = fig.add_subplot(122)
    ax2.imshow(image_right); ax2.axis("off")

    for (y1,x1),(y2,x2) in zip(locs_left_fg, locs_right_fg):
        color = projL[:, int(y1//PATCH_SIZE), int(x1//PATCH_SIZE)].numpy()
        con = ConnectionPatch(
            xyA=(x1,y1),
            xyB=(x2,y2),
            coordsA="data",
            coordsB="data",
            axesA=ax1,
            axesB=ax2,
            color=color,
            linewidth=0.8
        )
        ax2.add_artist(con)

    plt.savefig("sparse_matching.png", dpi=300)
    ok("Sparse matching saved.")

    print("🎉 Done.")

