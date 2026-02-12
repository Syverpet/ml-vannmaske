#!/usr/bin/env python3
"""
prepare_for_annotation.py
------------------------------------------------------
Creates random raster tiles from your aerial CIR mosaic and
an empty GeoPackage (for manual water annotation).
------------------------------------------------------
Edit the variables in the CONFIG section below, then run:
    python prepare_for_annotation.py
"""


CIR_list = [
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Vardo/ortho/eksport_6930823_1/eksport_6930823_1_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Moss/eksport_6794423_1_orto/33-10_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Evje/eksport_6843230_1/eksport_6843230_1_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Stad/ortho/eksport_6843623_1/eksport_6843623_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Holtalen/eksport_6843227_1/eksport_6843227_1_merged_1m.tif",
    
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Aurskog/eksport_6829244_1_orto/33-10_merged_1m.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Vagan/eksport_6843240_1/eksport_6843240_1m_merged.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Nordreisa/ortho/merged/nordreisa_merged_1m.tif",
]
for index, c in enumerate(CIR_list):

    MOSAIC_PATH = c
    # <-- path to your aerial image (GeoTIFF)
    OUT_DIR = r"C:/Users/syvpet/Documents/Prosjekter/Naturkart2025/Segmentering/metode/Vannmaske/data_pretrain/"          # <-- where results will be saved
    TILE_SIZE = 512                                 # pixels
    STRIDE = 512                                    # pixels (keep = TILE_SIZE for non-overlapping tiles)
    NUM_RANDOM_TILES = 1000                         # how many random tiles to sample
    EXPORT_PNG = True                               # also make 8-bit PNG tiles
    RANDOM_SEED = 43                               # reproducibility
    # ==============================================
    #!/usr/bin/env python3
    """
    prepare_for_annotation.py
    ------------------------------------------------------
    Creates random raster tiles from your aerial CIR mosaic and
    an empty GeoPackage (for manual water annotation).

    Now filters out tiles dominated by nodata / all-zero pixels
    using a fast, downsampled validity check.
    ------------------------------------------------------
    Edit CONFIG below, then run:
        python prepare_for_annotation.py
    """

    # Filtering (fast, approximate):
    MIN_VALID_RATIO = 0.70      # keep a tile only if >=70% pixels look valid in a quick sample
    DOWNSAMPLE_SIZE = 64        # evaluate validity on a 64x64 downsample per tile (very fast)
    MAX_TRIALS_MULTIPLIER = 20  # stop trying after NUM_RANDOM_TILES * this (prevents long loops)
    # ==============================================

    import json, random
    from pathlib import Path

    import numpy as np
    import geopandas as gpd
    from shapely.geometry import box, mapping
    import rasterio
    from rasterio.windows import Window
    from rasterio.enums import Resampling
    from PIL import Image

    def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

    def iter_grid_windows(width, height, tile_size, stride):
        for row_off in range(0, height - tile_size + 1, stride):
            for col_off in range(0, width - tile_size + 1, stride):
                yield Window(col_off=col_off, row_off=row_off, width=tile_size, height=tile_size)

    def quick_valid_ratio(src, window, sample=DOWNSAMPLE_SIZE):
        """Fast validity score in [0,1] using mask + nonzero check on a downsample."""
        # dataset mask (1st band mask is fine; >0 means valid sample)
        mask = src.read_masks(1, window=window, out_shape=(sample, sample),
                            resampling=Resampling.nearest) > 0
        # tiny read of pixel values (all bands) to catch 'all bands == 0' cases
        data = src.read(window=window, out_shape=(src.count, sample, sample),
                        resampling=Resampling.nearest)
        nonzero_any = np.any(data != 0, axis=0)  # HxW
        good = mask & nonzero_any
        return float(good.mean())

    def export_png_from_tiff(tiff_path, png_path):
        with rasterio.open(tiff_path) as src:
            arr = src.read()
        out = []
        for b in arr:
            finite = np.isfinite(b)
            if finite.any():
                lo, hi = np.percentile(b[finite], [1, 99])
                b = np.clip((b - lo) / (hi - lo + 1e-6), 0, 1)
            else:
                b = np.zeros_like(b)
            out.append((b * 255).astype(np.uint8))
        out = np.transpose(np.stack(out, 0), (1, 2, 0))
        Image.fromarray(out).save(png_path, compress_level=1)

    def main():
        random.seed(RANDOM_SEED)
        outdir = Path(OUT_DIR)
        tif_dir = outdir / "tiles" / "images"
        png_dir = outdir / "tiles" / "png"
        meta_dir = outdir / "meta"
        labels_dir = outdir / "labels"
        for d in [tif_dir, meta_dir, labels_dir]:
            ensure_dir(d)
        if EXPORT_PNG:
            ensure_dir(png_dir)

        kept = []
        skipped = 0
        attempts = 0
        with rasterio.open(MOSAIC_PATH) as src:
            all_windows = list(iter_grid_windows(src.width, src.height, TILE_SIZE, STRIDE))
            if not all_windows:
                raise RuntimeError("No windows generated. Check TILE_SIZE/STRIDE vs raster size.")
            # Randomize the pool; we'll scan until we have enough keeps or hit the attempt cap
            random.shuffle(all_windows)
            attempt_cap = min(len(all_windows), NUM_RANDOM_TILES * MAX_TRIALS_MULTIPLIER)

            features = []
            for w in all_windows:
                if len(kept) >= NUM_RANDOM_TILES or attempts >= attempt_cap:
                    break
                attempts += 1
                vr = quick_valid_ratio(src, w, sample=DOWNSAMPLE_SIZE)
                if vr < MIN_VALID_RATIO:
                    skipped += 1
                    continue

                # keep & write
                i = len(kept)
                tile_id = f"{index}_tile_{i:06d}"
                transform = rasterio.windows.transform(w, src.transform)
                profile = src.profile.copy()
                profile.update({"height": w.height, "width": w.width, "transform": transform})
                out_tif = tif_dir / f"{tile_id}.tif"
                with rasterio.open(out_tif, "w", **profile) as dst:
                    dst.write(src.read(window=w))
                if EXPORT_PNG:
                    export_png_from_tiff(out_tif, png_dir / f"{tile_id}.png")

                left, bottom, right, top = rasterio.windows.bounds(w, src.transform)
                features.append({
                    "type": "Feature",
                    "properties": {"tile_id": tile_id,
                                "row_off": int(w.row_off),
                                "col_off": int(w.col_off),
                                "width": int(w.width),
                                "height": int(w.height)},
                    "geometry": mapping(box(left, bottom, right, top))
                })
                kept.append(tile_id)

        # Save index
        with open(meta_dir / "tiles_index.geojson", "w") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f)

        # Empty labeling GeoPackage (create once)
        gpkg = labels_dir / "water_labels.gpkg"
        if not gpkg.exists():
            with rasterio.open(MOSAIC_PATH) as src:
                crs = src.crs
            gdf = gpd.GeoDataFrame({"class": []}, geometry=[], crs=crs)
            gdf.to_file(gpkg, layer="water", driver="GPKG")

        print(f"✅ Kept tiles: {len(kept)} | Skipped (low valid): {skipped} | Attempts: {attempts}")
        print(f"Tiles in: {tif_dir}")
        if EXPORT_PNG: print(f"PNGs in: {png_dir}")
        print(f"Tile index: {meta_dir / 'tiles_index.geojson'}")
        print(f"Label water in: {gpkg} (layer: water)")

    if __name__ == "__main__":
        main()


