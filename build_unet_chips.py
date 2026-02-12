

# ==================== CONFIG =====================
DATA_DIR         = r"C:/Users/syvpet/Documents/Prosjekter/Naturkart2025/Segmentering/metode/Vannmaske/data_pretrain"
TILES_IN_DIR     = rf"{DATA_DIR}\tiles\images"
TILES_OUT_DIR    = rf"{DATA_DIR}\tiles5bands\images"
MASKS_OUT_DIR    = rf"{DATA_DIR}\masks5bands\tiff"

LABELS_GPKG_PATH = rf"{DATA_DIR}\labels\water_labels.gpkg"
LABEL_LAYER_NAME = "water"
MASK_ALL_TOUCHED = False

# NEW: filter tiles based on presence of water polygons
ONLY_TILES_WITH_WATER = False  # True -> write ONLY tiles intersecting water labels

# CIR mosaics (you loop over these)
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

# Replace these with lists of DTM and CHM rasters that together cover Norway/your AOIs
CHM_TIF_LIST = [
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Vardo/NHM/chm/chm_Vardo__unfiltered.tif.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Evje/NHM/chm/chm_Evje__unfiltered.tif.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Moss/NHM/chm/chm_Evje__unfiltered.tif.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Stad/NHM/chm/chm_Stad__unfiltered.tif.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Holtalen/NHM/chm/chm_Holtalen__unfiltered.tif.tif",

    r"D:/Segmentering NiN/Naturkart segmentering 2025/Aurskog/NHM/chm/chm_Aurskog__unfiltered.tif.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Vagan/NHM/chm/chm_Vagan__unfiltered.tif.tif",
    r"D:/Segmentering NiN/Naturkart segmentering 2025/Nordreisa/NHM/chm/chm_Nordreisa__unfiltered.tif.tif",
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


# Selection / fallback behavior
REQUIRE_DTM = False
REQUIRE_CHM = False
FILL_VALUE_DTM = 0.0
FILL_VALUE_CHM = 0.0

# Resampling method for DTM/CHM
DTM_RESAMPLING = "bilinear"  # "nearest" or "bilinear"
CHM_RESAMPLING = "bilinear"
# ==================================================

import os, json
from pathlib import Path

import numpy as np
import geopandas as gpd
from shapely.geometry import box, mapping

import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from rasterio.features import rasterize


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _resampling(name: str):
    name = (name or "").lower().strip()
    if name == "nearest":
        return Resampling.nearest
    return Resampling.bilinear


def build_raster_index(paths):
    """
    Build a fast overlap index for a list of rasters:
    returns list of dicts: {path, crs, bounds_tuple, bounds_geom}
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
                    "geom": box(b.left, b.bottom, b.right, b.top),
                })
        except Exception as e:
            print(f"Warning: failed to index raster {p}: {e}")
    return idx


def choose_best_cover(tile_geom, raster_index):
    """
    Choose the raster that overlaps the tile the most (by intersection area).
    Returns item dict or None.
    """
    best = None
    best_area = 0.0
    for item in raster_index:
        if not item["geom"].intersects(tile_geom):
            continue
        inter = item["geom"].intersection(tile_geom)
        a = inter.area
        if a > best_area:
            best_area = a
            best = item
    return best


def read_surface_on_tile_grid(surface_path, tile_bounds, out_h, out_w, resampling, fill_value):
    """
    Read + resample a single-band raster over tile bounds into (out_h, out_w).
    Any area outside raster coverage becomes fill_value (using read_masks).
    """
    left, bottom, right, top = tile_bounds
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


def load_labels(reference_crs):
    """
    Load labels from GPKG, reproject to reference_crs, and build spatial index (sindex).
    Returns GeoDataFrame (may be empty).
    """
    if not os.path.exists(LABELS_GPKG_PATH):
        return gpd.GeoDataFrame(geometry=[], crs=reference_crs)

    labels = gpd.read_file(LABELS_GPKG_PATH, layer=LABEL_LAYER_NAME)
    if labels.empty:
        return labels

    if labels.crs != reference_crs:
        labels = labels.to_crs(reference_crs)

    # build spatial index if possible (geopandas will create it lazily; this forces build)
    try:
        _ = labels.sindex
    except Exception:
        pass

    return labels


def labels_intersect_bbox(labels, bbox_geom):
    """
    Efficiently get subset of label geometries intersecting bbox_geom.
    Returns GeoDataFrame subset (possibly empty).
    """
    if labels is None or labels.empty:
        return labels.iloc[0:0]

    # spatial index first (fast)
    try:
        idx = list(labels.sindex.intersection(bbox_geom.bounds))
        if not idx:
            return labels.iloc[0:0]
        sub = labels.iloc[idx]
        sub = sub[sub.geometry.intersects(bbox_geom)]
        return sub
    except Exception:
        # fallback
        sub = labels[labels.geometry.intersects(bbox_geom)]
        return sub


def main_for_cir(CIR_MOSAIC_PATH, dtm_index, chm_index):
    data_dir  = Path(DATA_DIR)
    tiles_in  = Path(TILES_IN_DIR)
    tiles_out = Path(TILES_OUT_DIR)
    masks_out = Path(MASKS_OUT_DIR)
    meta_dir  = data_dir / "meta"

    ensure_dir(tiles_out)
    ensure_dir(masks_out)
    ensure_dir(meta_dir)

    cir = rasterio.open(CIR_MOSAIC_PATH)
    cir_bounds_geom = box(*cir.bounds)

    # load labels in this CRS
    labels = load_labels(cir.crs)

    # CRS checks: enforce DTM/CHM rasters are same CRS as this CIR
    for item in dtm_index:
        if item["crs"] != cir.crs:
            raise RuntimeError(f"DTM CRS mismatch: {item['path']}\n  DTM: {item['crs']}\n  CIR: {cir.crs}")
    for item in chm_index:
        if item["crs"] != cir.crs:
            raise RuntimeError(f"CHM CRS mismatch: {item['path']}\n  CHM: {item['crs']}\n  CIR: {cir.crs}")

    tif_files = sorted([f for f in tiles_in.iterdir()
                        if f.is_file() and f.suffix.lower() in (".tif", ".tiff")])
    if not tif_files:
        raise RuntimeError(f"No tiles found in {TILES_IN_DIR}")

    kept_features = []
    n_total = 0
    n_kept = 0
    n_skipped_no_water = 0

    dtm_res = _resampling(DTM_RESAMPLING)
    chm_res = _resampling(CHM_RESAMPLING)

    for tile_path in tif_files:
        n_total += 1
        tile_id = tile_path.stem

        with rasterio.open(tile_path) as tsrc:
            if tsrc.crs != cir.crs:
                continue

            tb = tsrc.bounds
            tile_geom = box(tb.left, tb.bottom, tb.right, tb.top)

            # only tiles inside this CIR mosaic
            if not tile_geom.within(cir_bounds_geom):
                continue

            H, W = tsrc.height, tsrc.width
            transform = tsrc.transform
            cir_arr = tsrc.read().astype(np.float32)

        tile_bounds = (tb.left, tb.bottom, tb.right, tb.top)

        # ---- NEW: filter by water presence using GPKG labels ----
        bbox_geom = tile_geom  # same as bounds geom
        sub_labels = labels_intersect_bbox(labels, bbox_geom)

        has_water = (sub_labels is not None) and (not sub_labels.empty)
        if ONLY_TILES_WITH_WATER and not has_water:
            n_skipped_no_water += 1
            continue
        # --------------------------------------------------------

        # pick best DTM/CHM raster for this tile
        dtm_item = choose_best_cover(tile_geom, dtm_index) if dtm_index else None
        chm_item = choose_best_cover(tile_geom, chm_index) if chm_index else None

        if REQUIRE_DTM and dtm_item is None:
            continue
        if REQUIRE_CHM and chm_item is None:
            continue

        # read surfaces (or fill)
        if dtm_item is not None:
            dtm_arr = read_surface_on_tile_grid(
                dtm_item["path"], tile_bounds, H, W, dtm_res, FILL_VALUE_DTM
            )
        else:
            dtm_arr = np.full((H, W), FILL_VALUE_DTM, dtype=np.float32)

        if chm_item is not None:
            chm_arr = read_surface_on_tile_grid(
                chm_item["path"], tile_bounds, H, W, chm_res, FILL_VALUE_CHM
            )
        else:
            chm_arr = np.full((H, W), FILL_VALUE_CHM, dtype=np.float32)

        stack = np.vstack([cir_arr, dtm_arr[None, ...], chm_arr[None, ...]])

        # write tile
        tile_out_path = tiles_out / f"{tile_id}.tif"
        profile = cir.profile.copy()
        if "nodata" in profile:
            profile.pop("nodata", None)
        profile.update(width=W, height=H, transform=transform, count=stack.shape[0], dtype="float32")

        with rasterio.open(tile_out_path, "w", **profile) as dst:
            dst.write(stack)

        # write mask ONLY for kept tiles
        mask_arr = np.zeros((H, W), dtype=np.uint8)

        if has_water:
            # use the subset we already computed, and clip to bbox
            sub = sub_labels.copy()
            sub.geometry = sub.geometry.intersection(bbox_geom)

            shapes = [(geom, 1) for geom in sub.geometry if geom is not None and not geom.is_empty]
            if shapes:
                mask_arr = rasterize(
                    shapes=shapes,
                    out_shape=(H, W),
                    transform=transform,
                    fill=0,
                    all_touched=MASK_ALL_TOUCHED,
                    dtype=np.uint8
                ) * 255

        mask_out_path = masks_out / f"{tile_id}.tif"
        mask_profile = profile.copy()
        mask_profile.update(count=1, dtype=rasterio.uint8, nodata=0)
        with rasterio.open(mask_out_path, "w", **mask_profile) as mdst:
            mdst.write(mask_arr, 1)

        kept_features.append({
            "type": "Feature",
            "properties": {"tile_id": tile_id, "width": W, "height": H},
            "geometry": mapping(tile_geom)
        })
        n_kept += 1

    cir.close()

    tiles_index_path = Path(DATA_DIR) / "meta" / "tiles5bands_index.geojson"
    with open(tiles_index_path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": kept_features}, f)

    print(f"\nCIR: {CIR_MOSAIC_PATH}")
    print(f"Total tiles scanned: {n_total}")
    if ONLY_TILES_WITH_WATER:
        print(f"Skipped tiles with no water (GPKG): {n_skipped_no_water}")
    print(f"Tiles converted to 5-band: {n_kept}")
    print(f"Output tiles: {tiles_out}")
    print(f"Output masks: {masks_out}")
    print(f"Index: {tiles_index_path}")


def main():
    dtm_index = build_raster_index(DTM_TIF_LIST)
    chm_index = build_raster_index(CHM_TIF_LIST)

    if not dtm_index:
        print("Warning: DTM_TIF_LIST is empty or invalid. DTM band will be filled with FILL_VALUE_DTM.")
    if not chm_index:
        print("Warning: CHM_TIF_LIST is empty or invalid. CHM band will be filled with FILL_VALUE_CHM.")

    for cir_path in CIR_list:
        main_for_cir(cir_path, dtm_index, chm_index)


if __name__ == "__main__":
    main()
