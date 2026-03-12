#!/usr/bin/env python3
import sys
import os
import glob
import time
import argparse
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import rasterio
import rasterio.windows
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds, reproject
from omnicloudmask import predict_from_array
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import (
        Progress,
        SpinnerColumn,
        TextColumn,
        BarColumn,
        TaskProgressColumn,
        TimeElapsedColumn,
    )
    from rich.table import Table
    from rich.text import Text
    from rich import box

    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

    class _FallbackConsole:
        def print(self, *a, **kw):
            text = a[0] if a else ""
            if hasattr(text, "plain"):
                text = text.plain
            elif hasattr(text, "__str__"):
                text = str(text)
            print(text)

        def rule(self, *a, **kw):
            print("─" * 60)

    console = _FallbackConsole()

VERSION = "2.1.0"
ACCENT = "bright_cyan"
DIM = "dim white"
OK = "[bold green]✓[/bold green]"
WARN = "[bold yellow]⚠[/bold yellow]"
ERR = "[bold red]✗[/bold red]"


def banner():
    if not HAS_RICH:
        print("\n  cloudpurge v" + VERSION)
        print("  Remove clouds from Planet imagery\n")
        return
    art = Text()
    art.append("  ☁️  ", style="dim")
    art.append("cloud", style="bold bright_cyan")
    art.append("purge", style="bold white")
    art.append(f"  v{VERSION}\n", style="dim white")
    art.append("  Remove clouds from Planet imagery using Sentinel-2 infill", style="dim white")
    console.print(Panel(art, border_style="bright_cyan", box=box.ROUNDED, expand=False))


@dataclass
class ImagePair:
    planet: Path
    sentinel: Path
    label: str


def get_bbox_4326(filepath: str) -> tuple:
    with rasterio.open(filepath) as src:
        bounds = src.bounds
        crs = src.crs
        if crs and crs.to_epsg() != 4326:
            return transform_bounds(crs, "EPSG:4326", *bounds)
        return bounds


def calculate_iou(b1: tuple, b2: tuple) -> float:
    inter_minx = max(b1[0], b2[0])
    inter_miny = max(b1[1], b2[1])
    inter_maxx = min(b1[2], b2[2])
    inter_maxy = min(b1[3], b2[3])

    if inter_maxx <= inter_minx or inter_maxy <= inter_miny:
        return 0.0

    inter_area = (inter_maxx - inter_minx) * (inter_maxy - inter_miny)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])

    return inter_area / float(area1 + area2 - inter_area)


def find_pairs_in_folder(planet_dir: str, sentinel_dir: str) -> list:
    planet_files = sorted(glob.glob(os.path.join(planet_dir, "*.tiff")))
    sentinel_files = sorted(glob.glob(os.path.join(sentinel_dir, "*.tif")))

    if not planet_files:
        console.print(f"  {ERR} No .tiff files found in Planet folder: [bold]{planet_dir}[/bold]")
        sys.exit(1)
    if not sentinel_files:
        console.print(f"  {ERR} No .tif files found in Sentinel folder: [bold]{sentinel_dir}[/bold]")
        sys.exit(1)

    s_bboxes = {s: get_bbox_4326(s) for s in sentinel_files}
    pairs = []

    for p in planet_files:
        p_bbox = get_bbox_4326(p)
        best_match = None
        best_iou = 0.0

        for s, s_bbox in s_bboxes.items():
            iou = calculate_iou(p_bbox, s_bbox)
            if iou > best_iou:
                best_iou = iou
                best_match = s

        if best_match and best_iou > 0.1:
            pairs.append(ImagePair(Path(p), Path(best_match), Path(p).stem))
        else:
            console.print(
                f"  {WARN} No Sentinel match for [bold]{Path(p).name}[/bold] "
                f"(best IoU={best_iou:.3f}) — skipping"
            )

    if not pairs:
        console.print(f"  {ERR} Could not match any Planet↔Sentinel pairs by location.")
        sys.exit(1)

    return pairs


def reproject_sentinel_tile(
    sentinel_path: Path,
    n_bands: int,
    tile_h: int,
    tile_w: int,
    dst_crs,
    tile_transform,
) -> tuple:
    """
    Reprojeta o Sentinel para o grid exato de um tile do Planet.
    Retorna (data_sentinel, valid_mask, sentinel_n_bands).

    data_sentinel tem shape (n_bands, tile_h, tile_w) mas só as primeiras
    sentinel_n_bands bandas são preenchidas; o restante permanece zero.
    sentinel_n_bands indica quantas bandas o Sentinel realmente possui.
    """
    data_sentinel = np.zeros((n_bands, tile_h, tile_w), dtype=np.float32)

    with rasterio.open(sentinel_path) as src_s2:
        bands_to_read = list(range(1, min(n_bands, src_s2.count) + 1))
        src_nodata = src_s2.nodata

        for idx, band_idx in enumerate(bands_to_read):
            src_band = src_s2.read(band_idx).astype(np.float32)
            reproject(
                source=src_band,
                destination=data_sentinel[idx],
                src_transform=src_s2.transform,
                src_crs=src_s2.crs,
                dst_transform=tile_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )

    valid_mask = np.ones((tile_h, tile_w), dtype=bool)
    for i in range(len(bands_to_read)):
        band = data_sentinel[i]
        valid_mask &= ~np.isnan(band)
        valid_mask &= (band != 0)
        if src_nodata is not None:
            valid_mask &= ~np.isclose(band, src_nodata)

    # Número real de bandas reprojetadas (pode ser < n_bands do Planet)
    sentinel_n_bands = len(bands_to_read)

    return data_sentinel, valid_mask, sentinel_n_bands


def match_band(sentinel_band, planet_band, ref_mask):
    """
    Ajusta uma banda do Sentinel pra bater com a Planet.
    ref_mask = pixels limpos longe da nuvem usados como referência.
    """
    s_vals = sentinel_band[ref_mask].astype(np.float64)
    p_vals = planet_band[ref_mask].astype(np.float64)

    if len(s_vals) < 100 or len(p_vals) < 100:
        return sentinel_band

    s_p10, s_p50, s_p90 = np.percentile(s_vals, [10, 50, 90])
    p_p10, p_p50, p_p90 = np.percentile(p_vals, [10, 50, 90])

    s_range = s_p90 - s_p10
    if s_range < 1e-6:
        return sentinel_band

    scale = (p_p90 - p_p10) / s_range
    offset = p_p50 - s_p50 * scale

    return sentinel_band.astype(np.float64) * scale + offset


def process_tile(
    data_planet: np.ndarray,
    data_sentinel: np.ndarray,
    sentinel_valid: np.ndarray,
    sentinel_n_bands: int,
    cloud_classes: tuple,
    erode_px: int,
    feather_px: int,
    n_bands: int,
) -> tuple:
    """
    Processa um tile: cloud detect → erode → histogram match → feather → composite.

    Para as bandas que o Sentinel possui (0..sentinel_n_bands-1), aplica o blend
    normal com alpha feathering nos pixels de nuvem.

    Para as bandas extras do Planet (sentinel_n_bands..n_bands-1) que o Sentinel
    não cobre, mantém os pixels do Planet originais em toda a imagem — inclusive
    nos pixels de nuvem, garantindo que o output final tenha sempre N bandas.

    Retorna (data_final, cloud_raw, cloud_mask, hole_mask).
    """
    tile_h, tile_w = data_planet.shape[1], data_planet.shape[2]

    # Cloud detection
    if n_bands >= 4:
        input_arr = data_planet[[0, 1, 3], :, :] / 10000.0
    else:
        input_arr = data_planet[:3, :, :] / 10000.0

    cloud_raw = predict_from_array(input_arr)[0]
    cloud_mask = np.isin(cloud_raw, list(cloud_classes))

    # Erode (dilate hole)
    struct = np.ones((3, 3), dtype=bool)
    hole_mask = binary_dilation(cloud_mask, structure=struct, iterations=erode_px) if erode_px > 0 else cloud_mask.copy()
    hole_mask = hole_mask & sentinel_valid

    # Reference pixels: clean, far from cloud
    safe_zone = ~binary_dilation(hole_mask, structure=struct, iterations=feather_px)
    ref_mask = safe_zone & sentinel_valid

    # Histogram matching (apenas para as bandas que o Sentinel possui)
    sentinel_matched = np.copy(data_sentinel)
    for i in range(sentinel_n_bands):
        sentinel_matched[i] = match_band(data_sentinel[i], data_planet[i], ref_mask)

    # Feathering alpha (compartilhado pelas bandas Sentinel)
    dist_inside = distance_transform_edt(hole_mask).astype(np.float32)
    dist_outside = distance_transform_edt(~hole_mask).astype(np.float32)

    alpha = np.zeros((tile_h, tile_w), dtype=np.float32)
    alpha[hole_mask] = 1.0
    blend_pixels = ((dist_inside < feather_px) | (dist_outside < feather_px)) & ~hole_mask
    alpha[blend_pixels] = np.clip(1.0 - dist_outside[blend_pixels] / feather_px, 0.0, 1.0)
    alpha[~sentinel_valid] = 0.0

    # Composite
    # Bandas cobertas pelo Sentinel: blend Planet↔Sentinel via alpha
    # Bandas extras do Planet (sem par no Sentinel): mantém Planet intocado
    data_final = np.copy(data_planet)
    for i in range(sentinel_n_bands):
        data_final[i] = data_planet[i] * (1.0 - alpha) + sentinel_matched[i] * alpha
    # Bandas i >= sentinel_n_bands já estão corretas: data_final == data_planet (cópia)

    return data_final, cloud_raw, cloud_mask, hole_mask


def process_pair(
    pair: ImagePair,
    out_dir: Path,
    save_mask: bool = True,
    cloud_classes: tuple = (1, 3),
    erode_px: int = 15,
    feather_px: int = 30,
    tile_size: int = 2048,
    progress_cb=None,
) -> dict:
    """
    Processa um par Planet/Sentinel em tiles para manter uso de memória baixo.
    progress_cb(tiles_done, tiles_total) chamado após cada tile.
    """
    stats: dict = {}

    with rasterio.open(pair.planet) as src:
        profile = src.profile.copy()
        h, w = src.height, src.width
        n_bands = src.count
        dst_crs = src.crs
        dst_transform = src.transform

    out_dir.mkdir(parents=True, exist_ok=True)
    out_tif = out_dir / f"{pair.label}_limpo.tif"
    profile.update(count=n_bands, dtype="float32")

    mask_tif = out_dir / f"{pair.label}_mascara.tif" if save_mask else None
    mask_profile = profile.copy()
    if save_mask:
        mask_profile.update(count=1, dtype="uint8")

    # Tiling grid
    row_offsets = list(range(0, h, tile_size))
    col_offsets = list(range(0, w, tile_size))
    total_tiles = len(row_offsets) * len(col_offsets)

    # Accumulators
    total_cloud_px = 0
    total_replaced_px = 0
    total_no_infill_px = 0
    tiles_done = 0

    with rasterio.open(out_tif, "w", **profile) as dst_out:
        mask_dst = rasterio.open(mask_tif, "w", **mask_profile) if save_mask else None
        try:
            for row_off in row_offsets:
                for col_off in col_offsets:
                    tile_h = min(tile_size, h - row_off)
                    tile_w = min(tile_size, w - col_off)
                    window = rasterio.windows.Window(col_off, row_off, tile_w, tile_h)

                    # Read Planet tile
                    with rasterio.open(pair.planet) as src:
                        data_planet = src.read(window=window).astype(np.float32)
                        tile_transform = src.window_transform(window)

                    # Reproject Sentinel tile
                    data_sentinel, sentinel_valid, sentinel_n_bands = reproject_sentinel_tile(
                        pair.sentinel, n_bands, tile_h, tile_w, dst_crs, tile_transform
                    )

                    # Process tile
                    data_final, cloud_raw, cloud_mask, hole_mask = process_tile(
                        data_planet, data_sentinel, sentinel_valid, sentinel_n_bands,
                        cloud_classes, erode_px, feather_px, n_bands,
                    )

                    # Write tile
                    dst_out.write(data_final, window=window)
                    if mask_dst is not None:
                        mask_dst.write(cloud_raw.astype(np.uint8)[np.newaxis], window=window)

                    # Accumulate stats
                    total_cloud_px += int(cloud_mask.sum())
                    total_replaced_px += int(hole_mask.sum())
                    total_no_infill_px += int(cloud_mask.sum() - (cloud_mask & sentinel_valid).sum())

                    tiles_done += 1
                    if progress_cb:
                        progress_cb(tiles_done, total_tiles)

        finally:
            if mask_dst is not None:
                mask_dst.close()

    total_px = h * w
    stats["cloud_pct"] = total_cloud_px / total_px * 100
    stats["pixels_replaced"] = total_replaced_px
    stats["pixels_no_infill"] = total_no_infill_px
    stats["total_pixels"] = total_px
    stats["output"] = str(out_tif)
    if save_mask:
        stats["mask"] = str(mask_tif)
    stats["tiles"] = total_tiles

    return stats


def print_results(all_stats: list):
    if not HAS_RICH:
        for s in all_stats:
            no_infill = s.get("pixels_no_infill", 0)
            extra = f"  (kept {no_infill:,} cloudy — no Sentinel data)" if no_infill else ""
            print(f"  {s.get('label', '?')}  cloud={s['cloud_pct']:.1f}%  → {s['output']}{extra}")
        return

    table = Table(
        box=box.SIMPLE_HEAVY,
        border_style=ACCENT,
        title="[bold]Results[/bold]",
        title_style="bold white",
        show_lines=False,
    )
    table.add_column("Image", style="bold white", no_wrap=True)
    table.add_column("Cloud %", justify="right", style="yellow")
    table.add_column("Replaced", justify="right", style="green")
    table.add_column("Kept cloudy", justify="right", style=DIM)
    table.add_column("Tiles", justify="right", style=DIM)
    table.add_column("Output", style="green")

    for s in all_stats:
        pct = f"{s['cloud_pct']:.1f}%"
        replaced = f"{s['pixels_replaced']:,}"
        no_infill = s.get("pixels_no_infill", 0)
        kept = f"{no_infill:,}" if no_infill else "—"
        tiles = str(s.get("tiles", "?"))
        table.add_row(s.get("label", "—"), pct, replaced, kept, tiles, Path(s["output"]).name)

    console.print()
    console.print(table)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudpurge",
        description="Remove clouds from Planet imagery using Sentinel-2 infill.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    mode = p.add_argument_group("input mode (choose one)")
    mode.add_argument("--planet", type=str, help="Path to a single Planet .tif")
    mode.add_argument("--sentinel", type=str, help="Path to a single Sentinel .tif")
    mode.add_argument("--planet-dir", type=str, help="Folder with Planet .tiff files")
    mode.add_argument("--sentinel-dir", type=str, help="Folder with Sentinel .tif files")

    p.add_argument("-o", "--output", type=str, default="./output", help="Output directory (default: ./output)")
    p.add_argument("--no-mask", action="store_true", help="Skip saving cloud mask GeoTIFFs")
    p.add_argument(
        "--cloud-classes",
        type=str,
        default="1,3",
        help="Comma-separated OmniCloudMask class IDs to treat as cloud (default: 1,3)",
    )
    p.add_argument(
        "--erode",
        type=int,
        default=15,
        help="Pixels extras ao redor da nuvem para remover haze (default: 15px)",
    )
    p.add_argument(
        "--feather",
        type=int,
        default=30,
        help="Largura do gradiente de transição Planet↔Sentinel (default: 30px)",
    )
    p.add_argument(
        "--tile-size",
        type=int,
        default=2048,
        help="Tile size in pixels for tiled processing (default: 2048). "
             "Reduce if you hit memory errors; increase on machines with lots of RAM.",
    )
    p.add_argument("--version", action="version", version=f"cloudpurge {VERSION}")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    banner()

    has_single = args.planet and args.sentinel
    has_batch = args.planet_dir and args.sentinel_dir

    if not has_single and not has_batch:
        console.print(
            f"  {ERR} Provide either [bold]--planet + --sentinel[/bold] "
            f"or [bold]--planet-dir + --sentinel-dir[/bold]"
        )
        console.print()
        parser.print_help()
        sys.exit(1)

    if has_single and has_batch:
        console.print(f"  {WARN} Both single and batch inputs given — using single pair mode.")
        has_batch = False

    cloud_classes = tuple(int(c.strip()) for c in args.cloud_classes.split(","))
    out_dir = Path(args.output)
    save_mask = not args.no_mask
    tile_size = args.tile_size

    pairs = []

    if has_single:
        p_path, s_path = Path(args.planet), Path(args.sentinel)
        if not p_path.exists():
            console.print(f"  {ERR} Planet file not found: {p_path}")
            sys.exit(1)
        if not s_path.exists():
            console.print(f"  {ERR} Sentinel file not found: {s_path}")
            sys.exit(1)
        pairs.append(ImagePair(p_path, s_path, p_path.stem))
    else:
        pairs = find_pairs_in_folder(args.planet_dir, args.sentinel_dir)

    # Pre-compute tile counts for progress display
    pair_tile_counts = []
    for pair in pairs:
        with rasterio.open(pair.planet) as src:
            h, w = src.height, src.width
        n_tiles = len(range(0, h, tile_size)) * len(range(0, w, tile_size))
        pair_tile_counts.append(n_tiles)
    total_tiles_all = sum(pair_tile_counts)

    console.print(f"  [bold]Pairs:[/bold]      {len(pairs)}")
    console.print(f"  [bold]Output:[/bold]     {out_dir.resolve()}")
    console.print(f"  [bold]Masks:[/bold]      {'yes' if save_mask else 'no'}")
    console.print(f"  [bold]Classes:[/bold]    {cloud_classes}")
    console.print(f"  [bold]Erode:[/bold]      {args.erode}px")
    console.print(f"  [bold]Feather:[/bold]    {args.feather}px")
    console.print(f"  [bold]Tile size:[/bold]  {tile_size}px  ({total_tiles_all} tiles total)")
    console.print()

    all_stats = []
    t0 = time.time()

    if HAS_RICH:
        with Progress(
            SpinnerColumn(style=ACCENT),
            TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=30, style="dim", complete_style=ACCENT, finished_style="green"),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            for pair, n_tiles in zip(pairs, pair_tile_counts):
                task = progress.add_task(
                    f"[{ACCENT}]{pair.label}[/{ACCENT}]", total=n_tiles
                )

                def tile_cb(done, total, _task=task):
                    progress.update(_task, completed=done)

                stats = process_pair(
                    pair, out_dir,
                    save_mask=save_mask,
                    cloud_classes=cloud_classes,
                    erode_px=args.erode,
                    feather_px=args.feather,
                    tile_size=tile_size,
                    progress_cb=tile_cb,
                )
                stats["label"] = pair.label
                all_stats.append(stats)
    else:
        for i, (pair, n_tiles) in enumerate(zip(pairs, pair_tile_counts), 1):
            print(f"  [{i}/{len(pairs)}] {pair.label}  ({n_tiles} tiles)…")

            def tile_cb(done, total):
                if done % 4 == 0 or done == total:
                    print(f"    tile {done}/{total}", end="\r")

            stats = process_pair(
                pair, out_dir,
                save_mask=save_mask,
                cloud_classes=cloud_classes,
                erode_px=args.erode,
                feather_px=args.feather,
                tile_size=tile_size,
                progress_cb=tile_cb,
            )
            stats["label"] = pair.label
            all_stats.append(stats)
            print()

    elapsed = time.time() - t0

    print_results(all_stats)
    console.print()
    console.print(
        f"  {OK} Done in [bold]{elapsed:.1f}s[/bold]  →  "
        f"[link=file://{out_dir.resolve()}]{out_dir.resolve()}[/link]"
    )
    console.print()


if __name__ == "__main__":
    main()