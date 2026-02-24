
import os
import random
from pathlib import Path
from typing import Tuple
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageChops

import numpy as np
import math
import cv2

from torch.utils.data import Dataset

# ---------------- CONFIG -----------------
DATA_ROOT = ""  
CATEGORY = "bottle"  # choose subcategory
OUTPUT_DIR = "./mvtec_balanced_advanced"  # where synthetic balanced data will be written
IMG_SIZE = 224
DEVICE = "cpu"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

NUM_SYNTH_PER_IMAGE = 1    # how many synthetic anomalous variants to produce per good image
PROB_SCRATCH = 0.5
PROB_COPYPASTE = 0.9
PROB_NOISEPATCH = 0.9
PROB_OCCLUSION = 0.6
SAVE_MASKS = True  
BATCH_SIZE = 32
NUM_EPOCHS = 12
LR = 2e-4

# ------------------ utilities ------------------

def ensure_dirs():
    p_good = Path(OUTPUT_DIR) / "good"
    p_bad = Path(OUTPUT_DIR) / "anomaly"
    p_mask = Path(OUTPUT_DIR) / "masks"
    p_good.mkdir(parents=True, exist_ok=True)
    p_bad.mkdir(parents=True, exist_ok=True)
    if SAVE_MASKS:
        p_mask.mkdir(parents=True, exist_ok=True)
    return p_good, p_bad, p_mask


def pil_to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def cv_to_pil(img_cv: np.ndarray) -> Image.Image:
    img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img)

# --------- defect synthesis primitives ---------

def random_rot_scale(img: Image.Image, max_angle=15, scale_range=(0.9, 1.1)):
    angle = random.uniform(-max_angle, max_angle)
    scale = random.uniform(*scale_range)
    w, h = img.size
    img = img.rotate(angle, resample=Image.BILINEAR, expand=False)
    # simple resize for scale
    new_w = int(w * scale)
    new_h = int(h * scale)
    img = img.resize((new_w, new_h), resample=Image.BILINEAR)
    img = ImageOps.fit(img, (w, h))
    return img


def make_noise_patch(size: Tuple[int, int], kind='perlin') -> np.ndarray:
    # Basic textured patch using smoothed random noise
    h, w = size
    noise = np.random.randn(h, w).astype(np.float32)
    # smooth with gaussian
    k = max(3, int(min(h, w) / 8))
    noise = cv2.GaussianBlur(noise, (k | 1, k | 1), sigmaX=0)
    # normalize
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
    return (noise * 255).astype(np.uint8)


def paste_noise_patch(bg: Image.Image, bbox: Tuple[int,int,int,int], intensity=0.8) -> Tuple[Image.Image, Image.Image]:
    # bbox = (x0,y0,x1,y1) relative to bg coords
    x0,y0,x1,y1 = bbox
    pw = x1 - x0
    ph = y1 - y0
    patch = make_noise_patch((ph, pw))
    patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    # colorize patch slightly
    color_scale = np.random.uniform(0.6, 1.2, size=(3,))
    patch = (patch.astype(np.float32) * color_scale[None,None,:]).clip(0,255).astype(np.uint8)
    bg_cv = pil_to_cv(bg)
    alpha = np.random.uniform(0.6, 1.0)
    # blend
    bg_region = bg_cv[y0:y1, x0:x1].astype(np.float32)
    patch_f = patch.astype(np.float32)
    out = (1 - alpha) * bg_region + alpha * patch_f
    bg_cv[y0:y1, x0:x1] = out.astype(np.uint8)
    mask = np.zeros_like(bg_cv[:,:,0], dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return cv_to_pil(bg_cv), Image.fromarray(mask)


def copy_paste_texture(bg: Image.Image, src: Image.Image, bbox: Tuple[int,int,int,int]) -> Tuple[Image.Image, Image.Image]:
    # crop random patch from src, transform it, and paste into bg with alpha blending
    x0,y0,x1,y1 = bbox
    pw = x1 - x0
    ph = y1 - y0
    sw, sh = src.size
    cx = random.randint(0, max(0, sw - pw))
    cy = random.randint(0, max(0, sh - ph))
    crop = src.crop((cx, cy, cx+pw, cy+ph))
    # random color jitter -> use simple brightness/contrast
    enhancer = ImageEnhancer(crop)
    crop = enhancer.random_jitter()
    # optional elastic or blur
    crop = crop.filter(ImageFilter.GaussianBlur(radius=random.uniform(0,2)))
    # blend
    alpha = random.uniform(0.5, 0.95)
    bg_cv = pil_to_cv(bg).astype(np.float32)
    crop_cv = pil_to_cv(crop).astype(np.float32)
    region = bg_cv[y0:y1, x0:x1]
    out = (1-alpha)*region + alpha*crop_cv
    bg_cv[y0:y1, x0:x1] = out.clip(0,255).astype(np.uint8)
    mask = np.zeros_like(bg_cv[:,:,0], dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return cv_to_pil(bg_cv), Image.fromarray(mask)

class ImageEnhancer:
    def __init__(self, pil_img: Image.Image):
        self.img = pil_img
    def random_jitter(self):
        # brightness
        arr = np.array(self.img).astype(np.float32)
        b = random.uniform(0.7, 1.3)
        c = random.uniform(0.8, 1.2)
        arr = (arr - 127.5) * c + 127.5
        arr = arr * b
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


def draw_scratch(img: Image.Image, thickness_range=(1,6)) -> Tuple[Image.Image, Image.Image]:
    w,h = img.size
    canvas = Image.new('RGBA', (w,h), (0,0,0,0))
    draw = ImageDraw.Draw(canvas)
    num_lines = random.randint(1,3)
    mask = Image.new('L', (w,h), 0)
    mask_draw = ImageDraw.Draw(mask)
    for _ in range(num_lines):
        # random polyline
        n_pts = random.randint(3,6)
        pts = []
        x = random.randint(0, w-1)
        y = random.randint(0, h-1)
        for i in range(n_pts):
            x += random.randint(-w//5, w//5)
            y += random.randint(-h//5, h//5)
            x = max(0, min(w-1, x))
            y = max(0, min(h-1, y))
            pts.append((x,y))
        thickness = random.randint(*thickness_range)
        color = tuple([int(random.uniform(10,80)) for _ in range(3)] + [255])
        draw.line(pts, fill=color, width=thickness)
        mask_draw.line(pts, fill=255, width=thickness)
    composite = Image.alpha_composite(img.convert('RGBA'), canvas).convert('RGB')
    return composite, mask


def random_occlusion(img: Image.Image) -> Tuple[Image.Image, Image.Image]:
    w,h = img.size
    mask = Image.new('L', (w,h), 0)
    draw = ImageDraw.Draw(mask)
    # random polygon
    n = random.randint(3,8)
    pts = [(random.randint(0,w), random.randint(0,h)) for _ in range(n)]
    draw.polygon(pts, fill=255)
    # fill occlusion with blurred mean color
    mean = Image.fromarray(np.uint8(np.mean(np.array(img), axis=(0,1))))
    occlusion = Image.new('RGB', (w,h), tuple(mean.getpixel((0,0))))
    occlusion = occlusion.filter(ImageFilter.GaussianBlur(radius=random.uniform(2,6)))
    out = Image.composite(occlusion, img, mask)
    return out, mask

# ---------- high level synthesis pipeline ----------

def random_bbox(w:int,h:int, min_ratio=0.08, max_ratio=0.4):
    area = w*h
    target_area = random.uniform(min_ratio, max_ratio) * area
    # keep random aspect
    aspect = random.uniform(0.3, 3.0)
    ph = int(math.sqrt(target_area / aspect))
    pw = int(math.sqrt(target_area * aspect))
    ph = max(8, min(ph, h-1))
    pw = max(8, min(pw, w-1))
    x0 = random.randint(0, w - pw)
    y0 = random.randint(0, h - ph)
    return (x0, y0, x0+pw, y0+ph)


def synthesize_anomalous(img: Image.Image, pool_imgs: list) -> Tuple[Image.Image, Image.Image]:
    """Take a normal image and create a synthetic anomalous version plus binary mask.
    pool_imgs: list of PIL Image objects to source textures from (optional)
    """
    w,h = img.size
    combined_mask = Image.new('L', (w,h), 0)
    out = img.copy()

    # 1) copy-paste texture
    if pool_imgs and random.random() < PROB_COPYPASTE:
        bbox = random_bbox(w,h)
        src = random.choice(pool_imgs)
        try:
            out, mask1 = copy_paste_texture(out, src, bbox)
            combined_mask = ImageChops.lighter(combined_mask, mask1)
        except Exception:
            pass

    # 2) noise patch
    if random.random() < PROB_NOISEPATCH:
        bbox = random_bbox(w,h)
        try:
            out, mask2 = paste_noise_patch(out, bbox)
            combined_mask = ImageChops.lighter(combined_mask, mask2)
        except Exception:
            pass

    # 3) scratches
    if random.random() < PROB_SCRATCH:
        try:
            out, mask3 = draw_scratch(out)
            combined_mask = ImageChops.lighter(combined_mask, mask3)
        except Exception:
            pass

    # 4) occlusion
    if random.random() < PROB_OCCLUSION:
        try:
            out, mask4 = random_occlusion(out)
            combined_mask = ImageChops.lighter(combined_mask, mask4)
        except Exception:
            pass

    # final minor blur or color jitter to blend
    out = out.filter(ImageFilter.GaussianBlur(radius=random.uniform(0,1.5)))
    return out, combined_mask

# -------------- Dataset preparation --------------



def prepare_balanced_dataset():
    p_good_dst, p_bad_dst, p_mask_dst = ensure_dirs()
    src_good = Path(DATA_ROOT) / CATEGORY / "train" / "good"
    # gather a pool of source images for copy-paste
    pool = []
    for p in src_good.glob("*.png"):
        try:
            pool.append(Image.open(p).convert('RGB'))
        except Exception:
            continue

    count = 0
    for p in src_good.glob("*.png"):
        try:
            img = Image.open(p).convert('RGB')
        except Exception:
            continue
        # save original
        out_name = f"{p.stem}.png"
        img_resized = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE))
        img_resized.save(p_good_dst / out_name)

        # create synthetic anomalies
        for i in range(NUM_SYNTH_PER_IMAGE):
            syn, mask = synthesize_anomalous(ImageOps.fit(img, (IMG_SIZE, IMG_SIZE)), pool)
            name = f"{p.stem}_syn{i}.png"
            syn.save(p_bad_dst / name)
            if SAVE_MASKS:
                mask_name = f"{p.stem}_syn{i}_mask.png"
                mask.resize((IMG_SIZE, IMG_SIZE)).save(p_mask_dst / mask_name)
        count += 1
    print(f"Prepared dataset: {count} source images -> {NUM_SYNTH_PER_IMAGE} synth each.")
    print("Good:", len(list((Path(OUTPUT_DIR)/'good').glob('*.png'))))
    print("Anomaly:", len(list((Path(OUTPUT_DIR)/'anomaly').glob('*.png'))))


class MVTECBinaryDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root = Path(root_dir)
        self.transform = transform
        self.samples = []
        for p in (self.root / 'good').glob('*.png'):
            self.samples.append((p, 0))
        for p in (self.root / 'anomaly').glob('*.png'):
            self.samples.append((p, 1))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        p, lbl = self.samples[idx]
        img = Image.open(p).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, lbl


if __name__ == "__main__":
    prepare_balanced_dataset()

