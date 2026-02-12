#!/usr/bin/env python3
"""
predict_unet.py

Run tiled inference with a trained U-Net over 5-band input:
[CIR NIR, Red, Green, DTM, CHM].

- CIR mosaic: 1 m
- DTM mosaic: 10 m (resampled to CIR grid)
- CHM mosaic: 10 m (resampled to CIR grid)
"""

# ===================== CONFIG =====================
DATA_DIR          = r"C:/Users/syvpet/Documents/Prosjekter/Naturkart2025/Segmentering/metode/Vannmaske/data" 
TILES_TIF_DIR     = rf"{DATA_DIR}\tiles5bands\images"   # to infer channel count

CIR_vardo = r"D:/Segmentering NiN/Naturkart segmentering 2025/Vardo/ortho/eksport_6930823_1/eksport_6930823_1_merged_1m.tif"
CIR_stad = r"D:/Segmentering NiN/Naturkart segmentering 2025/Stad/ortho/eksport_6843623_1/eksport_6843623_merged_1m.tif"
CIR_holtalen = r"D:/Segmentering NiN/Naturkart segmentering 2025/Holtalen/eksport_6843227_1/eksport_6843227_1_merged_1m.tif" 
CIR_moss = r"D:/Segmentering NiN/Naturkart segmentering 2025/Moss/eksport_6794423_1_orto/33-10_merged_1m.tif"
CIR_evje = r"D:/Segmentering NiN/Naturkart segmentering 2025/Evje/eksport_6843230_1/eksport_6843230_1_merged_1m.tif"

CIR_aurskog = r"D:/Segmentering NiN/Naturkart segmentering 2025/Aurskog/eksport_6829244_1_orto/33-10_merged_1m.tif",
CIR_vagan = r"D:/Segmentering NiN/Naturkart segmentering 2025/Vagan/eksport_6843240_1/eksport_6843240_1m_merged.tif",
CIR_nordreisa = r"D:/Segmentering NiN/Naturkart segmentering 2025/Nordreisa/ortho/merged/nordreisa_merged_1m.tif",

CIR_MOSAIC_PATH   = CIR_vardo
#!/usr/bin/env python3

# DTM / CHM as lists of rasters
CHM_TIF_LIST = [
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Vardo/ortho/eksport_6930823_1/eksport_6930823_1_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Moss/eksport_6794423_1_orto/33-10_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Evje/eksport_6843230_1/eksport_6843230_1_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Stad/ortho/eksport_6843623_1/eksport_6843623_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Holtalen/eksport_6843227_1/eksport_6843227_1_merged_1m.tif",
    
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Aurskog/eksport_6829244_1_orto/33-10_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Vagan/eksport_6843240_1/eksport_6843240_1m_merged.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Nordreisa/ortho/merged/nordreisa_merged_1m.tif",

]
DTM_TIF_LIST = [
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Vardo/NHM/slope/slope_degrees_gaussian_5x5.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Evje/NHM/slope/slope_degrees_gaussian_5x5.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Moss/NHM/slope/slope_degrees_gaussian_5x5.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Stad/NHM/slope/slope_degrees_gaussian_5x5.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Holtalen/NHM/slope/slope_degrees_gaussian_5x5.tif",

    r"D:/Segmentering NiN/Naturkart segmentering 2025/Aurskog/NHM/slope/slope_degrees_gaussian_5x5.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Vagan/NHM/slope/slope_degrees_gaussian_5x5.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Nordreisa/NHM/slope/slope_degrees_gaussian_5x5.tif",
]


# Model + scaling
SCALING_JSON_PATH = rf"{DATA_DIR}\meta\global_scale.json"
MODEL_WEIGHTS     = rf"{DATA_DIR}\models\unet_best – Kopi.pt"
BASE_CHANNELS     = 64   # must match training

# Output
PRED_PROB_TIF     = rf"{DATA_DIR}\pred\water_prob.tif"
PRED_MASK_TIF     = rf"{DATA_DIR}\pred\water_mask.tif"
WRITE_HARD_MASK   = False
THRESHOLD         = 0.5

# Inference tiling
INF_TILE          = 1024
INF_OVERLAP       = 128

# Skip mostly-empty CIR windows (fast)
INF_VALID_SAMPLE_SIZE  = 32
INF_VALID_MIN_FRACTION = 0.02

# DTM/CHM read settings
DTM_RESAMPLING = "bilinear"  # "nearest" or "bilinear"
CHM_RESAMPLING = "bilinear"
FILL_VALUE_DTM = 0.0
FILL_VALUE_CHM = 0.0

# Compute
MIXED_PRECISION   = True
SEED = 42
# ==================================================

import os, json, random, gc
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds
from rasterio.enums import Resampling

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast

GLOBAL_SCALE_LO = None
GLOBAL_SCALE_HI = None


# ---------------- basic utils ----------------
def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_global_scale(path):
    with open(path, "r") as f:
        obj = json.load(f)
    lo = np.array(obj["lo"], dtype=np.float32)
    hi = np.array(obj["hi"], dtype=np.float32)
    return lo, hi


def img_to_input(arr):
    """arr: (C,H,W) float32 -> tensor [C,H,W] scaled to 0..1 with global percentiles."""
    arr = arr.astype(np.float32)
    if GLOBAL_SCALE_LO is not None:
        C, H, W = arr.shape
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


def _resampling(name: str):
    name = (name or "").lower().strip()
    if name == "nearest":
        return Resampling.nearest
    return Resampling.bilinear


# ---------------- DTM/CHM list indexing ----------------
def build_raster_index(paths):
    """
    Build a fast overlap index for a list of rasters:
    returns list of dicts: {path, crs, bounds_tuple}
    """
    idx = []
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        try:
            with rasterio.open(p) as src:
                b = src.bounds
                idx.append({
                    "path": p,
                    "crs": src.crs,
                    "bounds": (b.left, b.bottom, b.right, b.top),
                })
        except Exception as e:
            print(f"Warning: failed to index raster {p}: {e}")
    return idx


def _intersect_area(a, b):
    """a,b are bounds tuples (l,b,r,t). Return intersection area (in CRS units^2)."""
    l1, b1, r1, t1 = a
    l2, b2, r2, t2 = b
    l = max(l1, l2)
    r = min(r1, r2)
    bb = max(b1, b2)
    tt = min(t1, t2)
    if r <= l or tt <= bb:
        return 0.0
    return float((r - l) * (tt - bb))


def choose_best_cover(window_bounds, raster_index):
    """
    Choose the raster that overlaps the window the most (by bounds intersection area).
    Returns item dict or None.
    """
    best = None
    best_area = 0.0
    for item in raster_index:
        a = _intersect_area(window_bounds, item["bounds"])
        if a > best_area:
            best_area = a
            best = item
    return best


def read_surface_on_bounds(surface_path, window_bounds, out_h, out_w, resampling, fill_value):
    """
    Read + resample a single-band raster over bounds into (out_h, out_w).
    Any area outside raster coverage becomes fill_value (mask-based).
    """
    left, bottom, right, top = window_bounds
    with rasterio.open(surface_path) as src:
        win = from_bounds(left, bottom, right, top, src.transform)

        arr = src.read(
            1,
            window=win,
            out_shape=(out_h, out_w),
            resampling=resampling,
            boundless=True,
            fill_value=fill_value
        ).astype(np.float32)

        msk = src.read_masks(
            1,
            window=win,
            out_shape=(out_h, out_w),
            boundless=True
        )
        arr[msk == 0] = fill_value
        arr = np.nan_to_num(arr, nan=fill_value)
        return arr


# ---------------- UNet (same as your training) ----------------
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
        return self.conv(self.pool(x))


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
    def __init__(self, in_ch=5, out_ch=1, base=64):
        super().__init__()
        self.inc   = DoubleConv(in_ch, base)
        self.down1 = Down(base, base*2)
        self.down2 = Down(base*2, base*4)
        self.down3 = Down(base*4, base*8)
        self.down4 = Down(base*8, base*16)

        self.up1   = Up(base*16 + base*8, base*8)
        self.up2   = Up(base*8  + base*4, base*4)
        self.up3   = Up(base*4  + base*2, base*2)
        self.up4   = Up(base*2  + base,     base)

        self.outc  = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        return self.outc(x)


# ---------------- inference helpers ----------------
def make_gaussian_weight(h, w, pad=8, sigma=0.125):
    yy, xx = np.mgrid[0:h, 0:w]
    cy = (h - 1) / 2
    cx = (w - 1) / 2
    dy = (yy - cy) / (sigma * h)
    dx = (xx - cx) / (sigma * w)
    g = np.exp(-(dx**2 + dy**2)).astype(np.float32)

    if pad > 0:
        ramp = np.linspace(0, 1, pad, dtype=np.float32)
        g[:pad, :] *= ramp[:, None]
        g[-pad:, :] *= ramp[::-1][:, None]
        g[:, :pad] *= ramp[None, :]
        g[:, -pad:] *= ramp[::-1][None, :]
    return g


def quick_valid_fraction(cir_src, window, sample=INF_VALID_SAMPLE_SIZE):
    """Approximate fraction of non-zero, non-nodata CIR pixels in a window."""
    arr = cir_src.read(
        window=window,
        out_shape=(cir_src.count, sample, sample),
        resampling=Resampling.nearest
    )
    mask = cir_src.read_masks(
        1,
        window=window,
        out_shape=(sample, sample),
        resampling=Resampling.nearest
    ) > 0
    nonzero_any = np.any(arr != 0, axis=0)
    good = mask & nonzero_any
    return float(good.mean())


@torch.no_grad()
def predict_full(cir_path, model, device, dtm_index, chm_index):
    os.makedirs(os.path.dirname(PRED_PROB_TIF), exist_ok=True)
    if WRITE_HARD_MASK:
        os.makedirs(os.path.dirname(PRED_MASK_TIF), exist_ok=True)

    model.eval()

    weight_full = make_gaussian_weight(INF_TILE, INF_TILE)
    weight_t = torch.from_numpy(weight_full).to(device)

    dtm_res = _resampling(DTM_RESAMPLING)
    chm_res = _resampling(CHM_RESAMPLING)

    with rasterio.open(cir_path) as cir:
        H, W = cir.height, cir.width
        profile = cir.profile.copy()

        prob_sum = np.zeros((H, W), dtype=np.float32)
        w_sum    = np.zeros((H, W), dtype=np.float32)

        step = INF_TILE - 2 * INF_OVERLAP
        if step <= 0:
            raise ValueError("INF_OVERLAP too large; ensure 2*INF_OVERLAP < INF_TILE")

        rows = list(range(0, H, max(1, step)))
        cols = list(range(0, W, max(1, step)))

        def clamp(start, size, maxv):
            if start + size <= maxv:
                return start
            return max(0, maxv - size)

        for r0 in rows:
            r0 = clamp(r0, INF_TILE, H)
            for c0 in cols:
                c0 = clamp(c0, INF_TILE, W)

                h_win = min(INF_TILE, H - r0)
                w_win = min(INF_TILE, W - c0)
                win = Window(c0, r0, w_win, h_win)

                # skip nodata/empty CIR windows
                if quick_valid_fraction(cir, win) < INF_VALID_MIN_FRACTION:
                    continue

                # read CIR
                cir_arr = cir.read(window=win).astype(np.float32)  # (3,h,w)

                # bounds of this window in CRS
                left, bottom, right, top = rasterio.windows.bounds(win, cir.transform)
                wbounds = (left, bottom, right, top)

                # choose DTM/CHM rasters by best overlap
                dtm_item = choose_best_cover(wbounds, dtm_index) if dtm_index else None
                chm_item = choose_best_cover(wbounds, chm_index) if chm_index else None

                if dtm_item is not None:
                    dtm_arr = read_surface_on_bounds(dtm_item["path"], wbounds, h_win, w_win, dtm_res, FILL_VALUE_DTM)
                else:
                    dtm_arr = np.full((h_win, w_win), FILL_VALUE_DTM, dtype=np.float32)

                if chm_item is not None:
                    chm_arr = read_surface_on_bounds(chm_item["path"], wbounds, h_win, w_win, chm_res, FILL_VALUE_CHM)
                else:
                    chm_arr = np.full((h_win, w_win), FILL_VALUE_CHM, dtype=np.float32)

                stack = np.vstack([cir_arr, dtm_arr[None, ...], chm_arr[None, ...]])  # (5,h,w)

                # pad to INF_TILE for model
                if h_win != INF_TILE or w_win != INF_TILE:
                    pad = np.zeros((stack.shape[0], INF_TILE, INF_TILE), dtype=np.float32)
                    pad[:, :h_win, :w_win] = stack
                    stack = pad

                x = img_to_input(stack).unsqueeze(0).to(device)

                with autocast(device_type="cuda", dtype=torch.float16, enabled=MIXED_PRECISION):
                    logits = model(x)
                    probs = torch.sigmoid(logits)[0, 0]  # (INF_TILE, INF_TILE)

                probs = probs * weight_t
                probs_np = probs.float().cpu().numpy()[:h_win, :w_win]
                w_np = weight_full[:h_win, :w_win]

                prob_sum[r0:r0 + h_win, c0:c0 + w_win] += probs_np
                w_sum[r0:r0 + h_win, c0:c0 + w_win]    += w_np

        w_sum[w_sum == 0] = 1.0
        prob = prob_sum / w_sum

        out_prof = profile.copy()
        out_prof.update(driver="GTiff", count=1, dtype=rasterio.float32, compress="lzw")

        with rasterio.open(PRED_PROB_TIF, "w", **out_prof) as dst:
            dst.write(prob.astype(np.float32), 1)

        if WRITE_HARD_MASK:
            mask = (prob >= THRESHOLD).astype(np.uint8) * 255
            out_prof_m = profile.copy()
            out_prof_m.update(driver="GTiff", count=1, dtype=rasterio.uint8, compress="lzw", nodata=0)
            with rasterio.open(PRED_MASK_TIF, "w", **out_prof_m) as dst:
                dst.write(mask, 1)


def main():
    global GLOBAL_SCALE_LO, GLOBAL_SCALE_HI

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    GLOBAL_SCALE_LO, GLOBAL_SCALE_HI = load_global_scale(SCALING_JSON_PATH)
    print("Loaded scaling:", SCALING_JSON_PATH)

    # index dtm/chm once
    dtm_index = build_raster_index(DTM_TIF_LIST)
    chm_index = build_raster_index(CHM_TIF_LIST)
    if not dtm_index:
        print("Warning: DTM_TIF_LIST is empty/invalid; DTM band will be filled with", FILL_VALUE_DTM)
    if not chm_index:
        print("Warning: CHM_TIF_LIST is empty/invalid; CHM band will be filled with", FILL_VALUE_CHM)

    # CRS sanity check against CIR
    with rasterio.open(CIR_MOSAIC_PATH) as cir:
        cir_crs = cir.crs
    for item in dtm_index:
        if item["crs"] != cir_crs:
            raise RuntimeError(f"DTM CRS mismatch: {item['path']}\n  DTM: {item['crs']}\n  CIR: {cir_crs}")
    for item in chm_index:
        if item["crs"] != cir_crs:
            raise RuntimeError(f"CHM CRS mismatch: {item['path']}\n  CHM: {item['crs']}\n  CIR: {cir_crs}")

    # model expects 5 input channels
    in_channels = 5
    model = UNet(in_ch=in_channels, out_ch=1, base=BASE_CHANNELS).to(device)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    print("Loaded model:", MODEL_WEIGHTS)

    torch.cuda.empty_cache()
    gc.collect()

    print("Predicting full CIR mosaic using DTM/CHM lists...")
    predict_full(CIR_MOSAIC_PATH, model, device, dtm_index, chm_index)

    print("Done.")
    print("Prob:", PRED_PROB_TIF)
    if WRITE_HARD_MASK:
        print("Mask:", PRED_MASK_TIF)


if __name__ == "__main__":
    main()
