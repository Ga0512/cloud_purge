import os
import numpy as np
import rasterio
from glob import glob

INPUT_FOLDER = "../mosaico_nuvens"
OUTPUT_FOLDER = "../mosaico_nuvens_correct"
PERCENT_LOW = 2
PERCENT_HIGH = 98

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def percent_clip_scale(band, nodata_mask, low=2, high=98):
    """Aplica stretch percentil apenas nos pixels válidos."""
    valid = band[~nodata_mask]

    p_low = np.percentile(valid, low)
    p_high = np.percentile(valid, high)

    out = np.clip(band, p_low, p_high)
    out = (out - p_low) / (p_high - p_low)
    out = (out * 254 + 1).astype(np.uint8)  # válidos ficam entre 1–255

    out[nodata_mask] = 0  # nodata continua 0
    return out


for path in glob(os.path.join(INPUT_FOLDER, "*.tiff")):
    with rasterio.open(path) as src:
        red = src.read(6).astype(np.float32)
        green = src.read(4).astype(np.float32)
        blue = src.read(2).astype(np.float32)

        # Máscara de nodata: pixel é nodata se TODAS as bandas == 0
        # (ajuste o valor se seu nodata for diferente de 0)
        src_nodata = src.nodata if src.nodata is not None else 0
        nodata_mask = (red == src_nodata) & (green == src_nodata) & (blue == src_nodata)

        red = percent_clip_scale(red, nodata_mask, PERCENT_LOW, PERCENT_HIGH)
        green = percent_clip_scale(green, nodata_mask, PERCENT_LOW, PERCENT_HIGH)
        blue = percent_clip_scale(blue, nodata_mask, PERCENT_LOW, PERCENT_HIGH)

        profile = src.profile
        profile.update(
            dtype=rasterio.uint8,
            count=3,
            compress="lzw",
            nodata=0,
        )

        output_path = os.path.join(
            OUTPUT_FOLDER,
            os.path.basename(path).replace(".tif", "_RGB.tif"),
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(red, 1)
            dst.write(green, 2)
            dst.write(blue, 3)

    print(f"Saved: {output_path}")