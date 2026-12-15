"""Shared utilities: paths, image IO, SAM wrapper, visualisation helpers."""
import os
import glob
import json
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "dataset", "all")
OUT_DIR = os.path.join(ROOT, "outputs")
SPLIT_DIR = os.path.join(OUT_DIR, "splits")
SAM_DIR = os.path.join(OUT_DIR, "sam_masks")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
FIG_DIR = os.path.join(ROOT, "report", "figures")

for _d in (OUT_DIR, SPLIT_DIR, SAM_DIR, WEIGHTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

IMG_SIZE = 640


def list_images():
    return sorted(glob.glob(os.path.join(DATA_DIR, "*.jpg")))


def img_id(path):
    """Short stem used everywhere: e.g. 'not_damaged_100'."""
    return os.path.basename(path).split("_jpg")[0]


def imread_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imread_bgr(path):
    return cv2.imread(path, cv2.IMREAD_COLOR)


def load_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (m > 127).astype(np.uint8)


def save_mask(path, mask):
    cv2.imwrite(path, (mask > 0).astype(np.uint8) * 255)


# ---------------------------------------------------------------- SAM wrapper
def load_sam(weights_path=None, device="cpu"):
    """Load SAM ViT-B with a memory-efficient attention patch.

    The stock SAM image encoder materialises 64x64=4096-token attention maps
    (64 blocks x batch), ~3 GB peak on CPU. Patching Attention.forward to use
    torch's fused scaled_dot_product_attention keeps peak RSS ~1 GB, which
    lets the whole pipeline run on a 2 GB CPU-only box.
    """
    import torch
    import torch.nn.functional as F
    from segment_anything import sam_model_registry, SamPredictor
    from segment_anything.modeling.image_encoder import Attention

    weights_path = weights_path or os.path.join(WEIGHTS_DIR, "sam_vit_b_01ec64.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"SAM weights not found at {weights_path}. Run `python src/prepare_data.py --download-weights`."
        )

    def _sdpa_forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, H, W, self.proj.out_features)
        return self.proj(out)

    Attention.forward = _sdpa_forward
    sam = sam_model_registry["vit_b"](checkpoint=weights_path).to(device).eval()
    return SamPredictor(sam)


# ---------------------------------------------------------------- visualisation
def overlay_mask(img_rgb, mask, color=(0, 255, 0), alpha=0.45):
    out = img_rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    c = np.array(color, dtype=np.float32)
    out[m] = (1 - alpha) * out[m] + alpha * c
    return out.clip(0, 255).astype(np.uint8)


def draw_contours(img_rgb, mask, color=(0, 255, 0), thickness=2):
    out = img_rgb.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, thickness)
    return out


def label_strip(images, labels, pad=4, font_scale=0.55):
    """Horizontally stack same-height RGB images with text labels above."""
    h = images[0].shape[0]
    panels = []
    for im, lab in zip(images, labels):
        canvas = np.full((h + 30, im.shape[1], 3), 255, np.uint8)
        canvas[30:, :] = im
        cv2.putText(canvas, lab, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(canvas)
    return np.hstack(panels)


def grid(images, cols, pad=6, bg=(255, 255, 255)):
    """Stack same-size RGB images into a grid."""
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    canvas = np.full((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), bg, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        canvas[pad + r * (h + pad): pad + r * (h + pad) + h,
               pad + c * (w + pad): pad + c * (w + pad) + w] = im
    return canvas


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating,)) else int(o) if isinstance(o, (np.integer,)) else str(o))


def resize_long(im, size):
    h, w = im.shape[:2]
    s = size / max(h, w)
    if s == 1:
        return im
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=interp)
