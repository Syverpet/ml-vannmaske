
#!/usr/bin/env python3
"""
train_unet.py

Train (or continue training) a U-Net on 5-band tiles: [CIR NIR, Red, Green, DTM, CHM].

Key features:
- Manual val split via meta/val_tiles.txt (optional). Falls back to VAL_FRACTION.
- Resume training from RESUME_FROM_CHECKPOINT (optional).
- Loss: BCE + Tversky (encourages filled interiors).
- Augmentations: geometric (flip/rot) applied to image+mask;
  photometric (brightness/contrast/gamma) applied ONLY to the CIR bands (first 3 bands).

Performance feature:
- K-step training: do K optimizer steps per dataloader batch (reuse same batch K times).
  Useful when dataloading is slow and GPU is underutilized.

Metrics:
- Keeps IoU as the "best model" criterion.
- Additionally prints: precision, recall, F1, accuracy, and Dice on validation.

Timing:
- Prints per-batch time (optional) and per-epoch time.

NOTE:
- Reusing the same batch K times can increase overfitting if augmentation is weak.
  Consider enabling AUG_FLIP/AUG_ROT90 for robustness if using K_REUSE_STEPS > 1.
"""

# ===================== CONFIG =====================
DATA_DIR         = r"C:/Users/syvpet/Documents/Prosjekter/Naturkart2025/Segmentering/metode/Vannmaske/data_pretrain"

TILES_TIF_DIR    = rf"{DATA_DIR}\tiles5bands\images"
MASKS_TIF_DIR    = rf"{DATA_DIR}\masks5bands\tiff"

VAL_TILE_LIST_PATH = rf"{DATA_DIR}\meta\val_tiles.txt"
VAL_FRACTION       = 0.10

SAVE_BEST_WEIGHTS      = rf"{DATA_DIR}\models\unet_best.pt"
RESUME_FROM_CHECKPOINT = False #rf"{DATA_DIR}\models\unet_checkpoint.pt"
SCALING_JSON_PATH      = rf"{DATA_DIR}\meta\global_scale.json"

EPOCHS            = 150
BATCH_SIZE        = 8
LEARNING_RATE     = 3e-4
WEIGHT_DECAY      = 1e-5
MIXED_PRECISION   = True

BASE_CHANNELS     = 64  # must match predict script

# ---------------- K-step training ----------------
# Do K optimizer updates per dataloader batch before fetching next batch.
# Set to 1 to disable.
K_REUSE_STEPS        = 4
# Optional: shuffle the reuse order with tiny noise on CIR to avoid exact repeats (still fast)
REUSE_ADD_CIR_NOISE  = False
REUSE_NOISE_STD      = 0.005  # noise on normalized scale (0..1)

# ---------------- DataLoader performance knobs ----------------
NUM_WORKERS        = 8
PERSISTENT_WORKERS = True
PREFETCH_FACTOR    = 4
PIN_MEMORY         = True

# Optional: cache rasterio open handles per worker
ENABLE_RASTERIO_HANDLE_CACHE = True
RASTERIO_CACHE_MAX_OPEN_FILES = 10000  # per worker

# Optional: GDAL/rasterio cache settings
ENABLE_GDAL_ENV   = True
GDAL_CACHEMAX_MB  = 8192
GDAL_NUM_THREADS  = "ALL_CPUS"  # or None

# Optional: cuDNN benchmark
ENABLE_CUDNN_BENCHMARK = True

# ---------------- Timing / monitoring ----------------
PRINT_EPOCH_TIMING = True
PRINT_EVERY_BATCH_TIME = False      # prints every batch (very verbose)
PRINT_BATCH_EVERY  = 50             # if PRINT_EVERY_BATCH_TIME=False, print every N batches
SYNC_GPU_FOR_TIMING = False         # set True for accurate GPU step timing

PRINT_TILE_TIMING  = False          # extremely verbose / slow

# ---------------- Oversampling ----------------
ENABLE_OVERSAMPLING = False
OVERSAMPLE_SCALE    = 3.0
OVERSAMPLE_REF_FRAC = 0.05

# ---------------- Geometric augmentations (apply to ALL bands + mask) ----------------
AUG_FLIP          = False
AUG_ROT90         = False

# ---------------- Photometric augmentations (apply ONLY to CIR bands 0..2) ----------------
AUG_BRIGHTNESS    = False
AUG_CONTRAST      = False
AUG_GAMMA         = False
BRIGHTNESS_RANGE  = 0.20
CONTRAST_RANGE    = 0.20
GAMMA_RANGE       = 0.10

# ---------------- Global per-band percentile scaling ----------------
USE_GLOBAL_SCALE  = False
GLOBAL_P_LO       = 2.0
GLOBAL_P_HI       = 98.0
GLOBAL_SCALE_MAX_TILES = 100
GLOBAL_SCALE_SAMPLES_PER_TILE = 20000

# Which bands are CIR in the tile stack (first 3)
CIR_BAND_IDXS     = (0, 1, 2)

# Validation threshold for turning probs->binary
VAL_THRESHOLD     = 0.5

SEED = 42
# ==================================================

import os, json, random, gc, time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.env import Env

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast

GLOBAL_SCALE_LO = None
GLOBAL_SCALE_HI = None


def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def maybe_sync(device):
    if SYNC_GPU_FOR_TIMING and device.type == "cuda":
        torch.cuda.synchronize()


def read_raster(path):
    with rasterio.open(path) as src:
        return src.read()


def compute_global_scale_from_tiles(tile_paths, max_tiles=100, samples_per_tile=20000):
    if not tile_paths:
        raise RuntimeError("No tiles provided for global scaling computation.")

    paths = list(tile_paths)
    random.shuffle(paths)
    paths = paths[:max_tiles]

    samples_per_band = None
    for p in paths:
        arr = read_raster(p)  # (C,H,W)
        C, _, _ = arr.shape
        if samples_per_band is None:
            samples_per_band = [[] for _ in range(C)]
        for b in range(C):
            band = arr[b]
            valid = band[band != 0].astype(np.float32)
            if valid.size == 0:
                continue
            if valid.size > samples_per_tile:
                idx = np.random.choice(valid.size, samples_per_tile, replace=False)
                valid = valid[idx]
            samples_per_band[b].append(valid)

    lo = []
    hi = []
    for lst in samples_per_band:
        if not lst:
            lo.append(0.0); hi.append(1.0)
            continue
        data = np.concatenate(lst)
        lo.append(float(np.percentile(data, GLOBAL_P_LO)))
        hi.append(float(np.percentile(data, GLOBAL_P_HI)))

    lo = np.array(lo, dtype=np.float32)
    hi = np.array(hi, dtype=np.float32)
    hi = np.where(hi - lo < 1e-6, lo + 1.0, hi)
    return lo, hi


def save_global_scale(lo, hi, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"lo": lo.tolist(), "hi": hi.tolist()}, f)


def img_to_input(arr):
    arr = arr.astype(np.float32)
    if USE_GLOBAL_SCALE and GLOBAL_SCALE_LO is not None:
        C, _, _ = arr.shape
        out = np.empty_like(arr, dtype=np.float32)
        for c in range(C):
            lo = GLOBAL_SCALE_LO[c]
            hi = GLOBAL_SCALE_HI[c]
            band = (arr[c] - lo) / (hi - lo)
            band = np.clip(band, 0.0, 1.0)
            out[c] = band
        arr = out
    else:
        if arr.max() > 1:
            arr = arr / 255.0
    return torch.from_numpy(arr)


def mask_to_target(msk):
    if msk.ndim == 3:
        msk = msk[0]
    if msk.max() > 1:
        msk = (msk > 127).astype(np.float32)
    else:
        msk = msk.astype(np.float32)
    return torch.from_numpy(msk)


def list_tiles_and_masks():
    tiles_dir = Path(TILES_TIF_DIR)
    masks_dir = Path(MASKS_TIF_DIR)

    img_idx = {}
    for fn in tiles_dir.iterdir():
        if fn.is_file() and fn.suffix.lower() in (".tif", ".tiff"):
            img_idx[fn.stem] = str(fn)

    mask_idx = {}
    for fn in masks_dir.iterdir():
        if fn.is_file() and fn.suffix.lower() in (".tif", ".tiff"):
            mask_idx[fn.stem] = str(fn)

    shared = sorted(set(img_idx.keys()) & set(mask_idx.keys()))
    pairs = [(img_idx[k], mask_idx[k]) for k in shared]
    if not pairs:
        raise RuntimeError("No matching image/mask pairs found.")
    return pairs


def load_val_tile_ids():
    if not os.path.exists(VAL_TILE_LIST_PATH):
        return set()
    ids = set()
    with open(VAL_TILE_LIST_PATH, "r") as f:
        for line in f:
            t = line.strip()
            if not t:
                continue
            ids.add(os.path.splitext(t)[0])
    return ids


def split_train_val(pairs):
    val_ids = load_val_tile_ids()
    if val_ids:
        train_pairs, val_pairs = [], []
        for img_p, msk_p in pairs:
            stem = Path(img_p).stem
            (val_pairs if stem in val_ids else train_pairs).append((img_p, msk_p))
        if val_pairs:
            return train_pairs, val_pairs
        print("Warning: val_tiles.txt had no matches; falling back to random split.")

    pairs_copy = pairs[:]
    random.shuffle(pairs_copy)
    n_val = max(1, int(len(pairs_copy) * VAL_FRACTION))
    val_pairs = pairs_copy[:n_val]
    train_pairs = pairs_copy[n_val:]
    return train_pairs, val_pairs


def water_fraction(mask_path):
    msk = read_raster(mask_path)
    if msk.ndim == 3:
        msk = msk[0]
    return float((msk > 127).mean())


# ---------------- Dataset ----------------
class TileDataset(Dataset):
    def __init__(self, pairs,
                 aug_flip=True, aug_rot90=True,
                 aug_brightness=True, aug_contrast=True, aug_gamma=True):
        self.pairs = pairs
        self.aug_flip = aug_flip
        self.aug_rot90 = aug_rot90
        self.aug_brightness = aug_brightness
        self.aug_contrast = aug_contrast
        self.aug_gamma = aug_gamma

        self._img_src_cache = {}
        self._msk_src_cache = {}

    def __len__(self):
        return len(self.pairs)

    def _open_cached(self, path, is_mask=False):
        if not ENABLE_RASTERIO_HANDLE_CACHE:
            return rasterio.open(path)

        cache = self._msk_src_cache if is_mask else self._img_src_cache
        src = cache.get(path)
        if src is None:
            src = rasterio.open(path)
            cache[path] = src
            if len(cache) > RASTERIO_CACHE_MAX_OPEN_FILES:
                old_key = next(iter(cache.keys()))
                old_src = cache.pop(old_key)
                try:
                    old_src.close()
                except Exception:
                    pass
        return src

    def _read(self, path, is_mask=False):
        if not ENABLE_RASTERIO_HANDLE_CACHE:
            with rasterio.open(path) as src:
                return src.read()
        src = self._open_cached(path, is_mask=is_mask)
        return src.read()

    def _jitter_cir_only(self, img):
        img = img.astype(np.float32)
        cir = img[list(CIR_BAND_IDXS), :, :]

        if self.aug_brightness and BRIGHTNESS_RANGE > 0:
            bf = 1.0 + np.random.uniform(-BRIGHTNESS_RANGE, BRIGHTNESS_RANGE)
            cir = cir * bf

        if self.aug_contrast and CONTRAST_RANGE > 0:
            cf = 1.0 + np.random.uniform(-CONTRAST_RANGE, CONTRAST_RANGE)
            m = cir.mean()
            cir = (cir - m) * cf + m

        if self.aug_gamma and GAMMA_RANGE > 0:
            g = 1.0 + np.random.uniform(-GAMMA_RANGE, GAMMA_RANGE)
            maxv = float(cir.max()) if float(cir.max()) > 0 else 1.0
            x = np.clip(cir / maxv, 0.0, 1.0)
            x = x ** g
            cir = x * maxv

        img[list(CIR_BAND_IDXS), :, :] = cir
        return img

    def __getitem__(self, idx):
        t0 = time.perf_counter()

        img_p, msk_p = self.pairs[idx]
        img = self._read(img_p, is_mask=False)
        msk = self._read(msk_p, is_mask=True)

        if img.ndim == 2:
            img = img[None, ...]
        if msk.ndim == 2:
            msk = msk[None, ...]

        if self.aug_flip and random.random() < 0.5:
            img = img[..., :, ::-1]
            msk = msk[..., :, ::-1]
        if self.aug_flip and random.random() < 0.5:
            img = img[..., ::-1, :]
            msk = msk[..., ::-1, :]
        if self.aug_rot90:
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                msk = np.rot90(msk, k, axes=(1, 2)).copy()

        if self.aug_brightness or self.aug_contrast or self.aug_gamma:
            img = self._jitter_cir_only(img)

        x = img_to_input(img)
        y = mask_to_target(msk)

        if PRINT_TILE_TIMING:
            dt = (time.perf_counter() - t0) * 1000.0
            print(f"Tile {idx}: {dt:.1f} ms  ({Path(img_p).name})")

        return x, y


# ---------------- UNet ----------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        x = self.pool(x)
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=64):
        super().__init__()
        self.inc   = DoubleConv(in_ch, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)
        self.down4 = Down(base * 8, base * 16)

        self.up1   = Up(base * 16 + base * 8, base * 8)
        self.up2   = Up(base * 8  + base * 4, base * 4)
        self.up3   = Up(base * 4  + base * 2, base * 2)
        self.up4   = Up(base * 2  + base,     base)

        self.outc  = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x,  x3)
        x = self.up3(x,  x2)
        x = self.up4(x,  x1)
        return self.outc(x)


# ---------------- Loss ----------------
def tversky_loss(logits, targets, alpha=0.3, beta=0.7, eps=1e-6):
    probs = torch.sigmoid(logits)
    targets = targets.float()

    tp = (probs * targets).sum(dim=(1, 2, 3))
    fp = (probs * (1 - targets)).sum(dim=(1, 2, 3))
    fn = ((1 - probs) * targets).sum(dim=(1, 2, 3))

    ti = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return (1 - ti).mean()


def bce_tversky(logits, targets, bce_w=0.2, tv_w=0.8, alpha=0.3, beta=0.7):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    tv  = tversky_loss(logits, targets, alpha=alpha, beta=beta)
    return bce_w * bce + tv_w * tv


# ---------------- Validation metrics ----------------
@torch.no_grad()
def val_metrics_from_logits(logits, targets, thr=0.5, eps=1e-6):
    """
    Returns dict with:
    - iou
    - precision
    - recall
    - f1
    - accuracy
    - dice
    - specificity
    - balanced_accuracy
    Computed over the batch, then averaged across batches in caller.
    """
    probs = torch.sigmoid(logits)
    preds = (probs > thr).float()
    targets = targets.float()

    tp = (preds * targets).sum(dim=(1, 2, 3))
    fp = (preds * (1 - targets)).sum(dim=(1, 2, 3))
    fn = ((1 - preds) * targets).sum(dim=(1, 2, 3))
    tn = ((1 - preds) * (1 - targets)).sum(dim=(1, 2, 3))

    precision = (tp + eps) / (tp + fp + eps)
    recall    = (tp + eps) / (tp + fn + eps)
    f1        = (2 * precision * recall + eps) / (precision + recall + eps)
    accuracy  = (tp + tn + eps) / (tp + tn + fp + fn + eps)

    iou       = (tp + eps) / (tp + fp + fn + eps)
    dice      = (2 * tp + eps) / (2 * tp + fp + fn + eps)

    specificity = (tn + eps) / (tn + fp + eps)
    bal_acc     = 0.5 * (recall + specificity)

    # average across batch items
    out = {
        "iou": float(iou.mean().item()),
        "precision": float(precision.mean().item()),
        "recall": float(recall.mean().item()),
        "f1": float(f1.mean().item()),
        "accuracy": float(accuracy.mean().item()),
        "dice": float(dice.mean().item()),
        "specificity": float(specificity.mean().item()),
        "balanced_accuracy": float(bal_acc.mean().item()),
    }
    return out


def build_sampler_weights(train_pairs):
    if not ENABLE_OVERSAMPLING:
        return None
    ws = []
    for _, msk_p in train_pairs:
        wfrac = water_fraction(msk_p)
        boost = min(wfrac / max(OVERSAMPLE_REF_FRAC, 1e-6), 1.0)
        ws.append(1.0 + OVERSAMPLE_SCALE * boost)
    return torch.tensor(ws, dtype=torch.float)


def maybe_add_reuse_noise(x):
    """
    Optional tiny noise added ONLY to CIR bands on already-normalized tensor x (B,C,H,W),
    to reduce exact-repeat effect during K-step reuse.
    """
    if not REUSE_ADD_CIR_NOISE:
        return x
    # noise on CIR channels only
    with torch.no_grad():
        noise = torch.randn((x.shape[0], len(CIR_BAND_IDXS), x.shape[2], x.shape[3]),
                            device=x.device, dtype=x.dtype) * REUSE_NOISE_STD
        x[:, list(CIR_BAND_IDXS), :, :] = torch.clamp(
            x[:, list(CIR_BAND_IDXS), :, :] + noise, 0.0, 1.0
        )
    return x


def train_model(train_pairs, val_pairs, in_channels, device):
    model = UNet(in_ch=in_channels, out_ch=1, base=BASE_CHANNELS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = GradScaler(enabled=MIXED_PRECISION)

    start_epoch = 1
    if RESUME_FROM_CHECKPOINT and os.path.exists(RESUME_FROM_CHECKPOINT):
        ckpt = torch.load(RESUME_FROM_CHECKPOINT, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state"])
        if "epoch" in ckpt:
            start_epoch = int(ckpt["epoch"]) + 1
        print(f"Resuming from {RESUME_FROM_CHECKPOINT}, starting epoch {start_epoch}")

    train_ds = TileDataset(
        train_pairs,
        aug_flip=AUG_FLIP,
        aug_rot90=AUG_ROT90,
        aug_brightness=AUG_BRIGHTNESS,
        aug_contrast=AUG_CONTRAST,
        aug_gamma=AUG_GAMMA,
    )
    val_ds = TileDataset(
        val_pairs,
        aug_flip=False,
        aug_rot90=False,
        aug_brightness=False,
        aug_contrast=False,
        aug_gamma=False,
    )

    weights = build_sampler_weights(train_pairs)
    if weights is not None:
        sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_dl = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=PERSISTENT_WORKERS,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=max(1, NUM_WORKERS // 2),
        pin_memory=PIN_MEMORY,
    )

    best_iou = -1.0
    Path(os.path.dirname(SAVE_BEST_WEIGHTS)).mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, start_epoch + EPOCHS):
        epoch_t0 = time.perf_counter()

        # ---------------- train ----------------
        model.train()
        train_t0 = time.perf_counter()
        run_loss = 0.0
        steps = 0

        for bi, (x, y) in enumerate(train_dl, start=1):
            batch_wall_t0 = time.perf_counter()

            x = x.to(device, non_blocking=True)
            y = y.unsqueeze(1).to(device, non_blocking=True)

            # Do K optimizer steps with the same batch
            k_steps = max(int(K_REUSE_STEPS), 1)
            maybe_sync(device)
            gpu_t0 = time.perf_counter()

            last_loss_val = None
            for ki in range(k_steps):
                opt.zero_grad(set_to_none=True)

                x_k = maybe_add_reuse_noise(x) if (ki > 0) else x  # optional noise on repeats

                with autocast(device_type="cuda", dtype=torch.float16, enabled=MIXED_PRECISION):
                    logits = model(x_k)
                    loss = bce_tversky(logits, y, bce_w=0.2, tv_w=0.8, alpha=0.3, beta=0.7)

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                run_loss += float(loss.item())
                steps += 1
                last_loss_val = float(loss.item())

            maybe_sync(device)
            gpu_dt = time.perf_counter() - gpu_t0
            batch_wall_dt = time.perf_counter() - batch_wall_t0

            if PRINT_EVERY_BATCH_TIME:
                print(
                    f"  [Epoch {epoch:03d} | Batch {bi:05d}] "
                    f"wall={batch_wall_dt:.3f}s  gpu_block={gpu_dt:.3f}s  "
                    f"k={k_steps}  loss(last)={last_loss_val:.4f}"
                )
            else:
                if (bi % PRINT_BATCH_EVERY == 0):
                    print(
                        f"  [Epoch {epoch:03d} | Batch {bi:05d}] "
                        f"wall={batch_wall_dt:.3f}s  gpu_block={gpu_dt:.3f}s  "
                        f"k={k_steps}  loss(last)={last_loss_val:.4f}"
                    )

        train_dt = time.perf_counter() - train_t0
        avg_loss = run_loss / max(steps, 1)

        # ---------------- validation ----------------
        model.eval()
        val_t0 = time.perf_counter()

        # aggregate metrics by averaging batch-level metrics
        sums = {
            "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "accuracy": 0.0, "dice": 0.0, "specificity": 0.0, "balanced_accuracy": 0.0
        }
        n_batches = 0

        with torch.no_grad():
            for x, y in val_dl:
                x = x.to(device, non_blocking=True)
                y = y.unsqueeze(1).to(device, non_blocking=True)
                with autocast(device_type="cuda", dtype=torch.float16, enabled=MIXED_PRECISION):
                    logits = model(x)

                m = val_metrics_from_logits(logits, y, thr=VAL_THRESHOLD)
                for k in sums.keys():
                    sums[k] += m[k]
                n_batches += 1

        if n_batches == 0:
            raise RuntimeError("Validation loader returned 0 batches.")

        for k in sums.keys():
            sums[k] /= n_batches

        val_dt = time.perf_counter() - val_t0
        epoch_total_dt = time.perf_counter() - epoch_t0

        # Print summary
        print(
            f"[Epoch {epoch:03d}] "
            f"loss={avg_loss:.4f} | "
            f"val IoU={sums['iou']:.4f} | "
            f"P={sums['precision']:.4f} R={sums['recall']:.4f} F1={sums['f1']:.4f} | "
            f"Acc={sums['accuracy']:.4f} Dice={sums['dice']:.4f} | "
            f"Spec={sums['specificity']:.4f} BalAcc={sums['balanced_accuracy']:.4f}"
        )

        if PRINT_EPOCH_TIMING:
            print(
                f"  timing: train={train_dt:.1f}s  val={val_dt:.1f}s  epoch_total={epoch_total_dt:.1f}s  "
                f"(optimizer_steps={steps})"
            )

        # Save best by IoU (as requested)
        if sums["iou"] > best_iou:
            best_iou = sums["iou"]
            torch.save(model.state_dict(), SAVE_BEST_WEIGHTS)
            print(f"  Saved best model to {SAVE_BEST_WEIGHTS} (IoU={best_iou:.4f})")

        # checkpoint
        ckpt_path = os.path.join(os.path.dirname(SAVE_BEST_WEIGHTS), "unet_checkpoint.pt")
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "best_iou": best_iou,
                "k_reuse_steps": int(K_REUSE_STEPS),
            },
            ckpt_path,
        )

    model.load_state_dict(torch.load(SAVE_BEST_WEIGHTS, map_location=device))
    return model


def main():
    global GLOBAL_SCALE_LO, GLOBAL_SCALE_HI

    set_seed(SEED)

    if ENABLE_CUDNN_BENCHMARK:
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        try:
            props = torch.cuda.get_device_properties(0)
            print(f"GPU: {props.name} | VRAM: {props.total_memory/1024**3:.1f} GB")
        except Exception:
            pass

    pairs = list_tiles_and_masks()
    train_pairs, val_pairs = split_train_val(pairs)
    print(f"Total pairs: {len(pairs)} | Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    arr0 = read_raster(train_pairs[0][0])
    in_channels = int(arr0.shape[0])
    print(f"Detected input channels: {in_channels}")

    if USE_GLOBAL_SCALE:
        img_paths = [p for (p, _) in pairs]
        GLOBAL_SCALE_LO, GLOBAL_SCALE_HI = compute_global_scale_from_tiles(
            img_paths,
            max_tiles=GLOBAL_SCALE_MAX_TILES,
            samples_per_tile=GLOBAL_SCALE_SAMPLES_PER_TILE
        )
        print("Global scale LO:", GLOBAL_SCALE_LO)
        print("Global scale HI:", GLOBAL_SCALE_HI)
        save_global_scale(GLOBAL_SCALE_LO, GLOBAL_SCALE_HI, SCALING_JSON_PATH)
        print(f"Saved global scaling to {SCALING_JSON_PATH}")
    else:
        GLOBAL_SCALE_LO, GLOBAL_SCALE_HI = None, None

    _ = train_model(train_pairs, val_pairs, in_channels, device)

    torch.cuda.empty_cache()
    gc.collect()

    print("Training complete.")
    print("Best model:", SAVE_BEST_WEIGHTS)


if __name__ == "__main__":
    if ENABLE_GDAL_ENV:
        env_kwargs = {"GDAL_CACHEMAX": int(GDAL_CACHEMAX_MB)}
        if GDAL_NUM_THREADS:
            env_kwargs["GDAL_NUM_THREADS"] = str(GDAL_NUM_THREADS)
        with Env(**env_kwargs):
            main()
    else:
        main()