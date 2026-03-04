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

VERSION = "2.0.0"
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


def find_pairs_in_folder(planet_dir: str, sentinel_dir: str) -> list[ImagePair]:
    planet_files = sorted(glob.glob(os.path.join(planet_dir, "*.tiff")))
    sentinel_files = sorted(glob.glob(os.path.join(sentinel_dir, "*.tif")))

    if not planet_files:
        console.print(f"  {ERR} No .tiff files found in Planet folder: [bold]{planet_dir}[/bold]")
        sys.exit(1)
    if not sentinel_files:
        console.print(f"  {ERR} No .tif files found in Sentinel folder: [bold]{sentinel_dir}[/bold]")
        sys.exit(1)

    s_bboxes = {s: get_bbox_4326(s) for s in sentinel_files}
    pairs: list[ImagePair] = []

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
            console.print(f"  {WARN} No Sentinel match for [bold]{Path(p).name}[/bold] (best IoU={best_iou:.3f}) — skipping")

    if not pairs:
        console.print(f"  {ERR} Could not match any Planet↔Sentinel pairs by location.")
        sys.exit(1)

    return pairs


def reproject_sentinel_to_planet(pair: ImagePair, n_bands: int, h: int, w: int,
                                  dst_crs, dst_transform) -> tuple[np.ndarray, np.ndarray]:
    """
    Reprojeta o Sentinel para o grid exato do Planet (CRS + transform + shape).
    Retorna (data_sentinel, valid_mask).
    """
    data_sentinel = np.zeros((n_bands, h, w), dtype=np.float32)

    with rasterio.open(pair.sentinel) as src_s2:
        bands_to_read = list(range(1, min(n_bands, src_s2.count) + 1))
        src_nodata = src_s2.nodata

        for idx, band_idx in enumerate(bands_to_read):
            src_band = src_s2.read(band_idx).astype(np.float32)
            reproject(
                source=src_band,
                destination=data_sentinel[idx],
                src_transform=src_s2.transform,
                src_crs=src_s2.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )

    # Máscara de validade: pixel válido se nenhuma banda é NaN/zero/nodata
    valid_mask = np.ones((h, w), dtype=bool)
    for i in range(min(len(bands_to_read), n_bands)):
        band = data_sentinel[i]
        valid_mask &= ~np.isnan(band)
        valid_mask &= (band != 0)
        if src_nodata is not None:
            valid_mask &= ~np.isclose(band, src_nodata)

    return data_sentinel, valid_mask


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


def process_pair(
    pair: ImagePair,
    out_dir: Path,
    save_mask: bool = True,
    cloud_classes: tuple = (1, 3),
    erode_px: int = 15,
    feather_px: int = 30,
) -> dict:
    stats: dict = {}

    # ── Lê Planet (camada de cima) ──
    with rasterio.open(pair.planet) as src:
        profile = src.profile.copy()
        h, w = src.height, src.width
        data_planet = src.read().astype(np.float32)
        n_bands = data_planet.shape[0]
        dst_crs = src.crs
        dst_transform = src.transform

    # ── Reprojeta Sentinel (camada de baixo) ──
    data_sentinel, sentinel_valid = reproject_sentinel_to_planet(
        pair, n_bands, h, w, dst_crs, dst_transform
    )

    # ── Detecta nuvem no Planet ──
    if n_bands >= 4:
        input_arr = data_planet[[0, 1, 3], :, :] / 10000.0
    else:
        input_arr = data_planet[:3, :, :] / 10000.0

    cloud_raw = predict_from_array(input_arr)[0]
    cloud_mask = np.isin(cloud_raw, list(cloud_classes))

    # ── Erode a máscara: abre o buraco um pouco maior pra pegar o haze ──
    struct = np.ones((3, 3), dtype=bool)
    if erode_px > 0:
        hole_mask = binary_dilation(cloud_mask, structure=struct, iterations=erode_px)
    else:
        hole_mask = cloud_mask.copy()

    # Só fura onde o Sentinel tem dado válido
    hole_mask = hole_mask & sentinel_valid

    stats["cloud_pct"] = cloud_mask.sum() / cloud_mask.size * 100
    stats["pixels_replaced"] = int(hole_mask.sum())
    stats["pixels_no_infill"] = int(cloud_mask.sum() - (cloud_mask & sentinel_valid).sum())
    stats["total_pixels"] = int(cloud_mask.size)

    # ── Zona de referência: longe da nuvem, limpa nos dois lados ──
    # Pega pixels que estão fora do buraco E fora da zona de feathering
    safe_zone = ~binary_dilation(hole_mask, structure=struct, iterations=feather_px)
    ref_mask = safe_zone & sentinel_valid

    # ── Ajusta Sentinel pra bater com Planet (histogram matching) ──
    sentinel_matched = np.copy(data_sentinel)
    for i in range(n_bands):
        sentinel_matched[i] = match_band(data_sentinel[i], data_planet[i], ref_mask)

    # ── Feathering: transição suave na borda do buraco ──
    # Distância de cada pixel do buraco até a borda → gradiente 0..1
    dist_inside = distance_transform_edt(hole_mask).astype(np.float32)
    dist_outside = distance_transform_edt(~hole_mask).astype(np.float32)

    # Zona de blend: feather_px pixels ao redor da borda
    blend_zone = (dist_inside < feather_px) | (dist_outside < feather_px)
    total_dist = dist_inside + dist_outside
    total_dist[total_dist == 0] = 1  # evita divisão por zero

    # alpha = 1 dentro do buraco, 0 fora, gradiente na transição
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[hole_mask] = 1.0
    blend_pixels = blend_zone & ~hole_mask
    alpha[blend_pixels] = np.clip(
        1.0 - dist_outside[blend_pixels] / feather_px, 0.0, 1.0
    )

    # Onde Sentinel não é válido, alpha volta pra 0 (mantém Planet)
    alpha[~sentinel_valid] = 0.0

    # ── Composita: Planet por cima, Sentinel pela janela ──
    data_final = np.copy(data_planet)
    for i in range(n_bands):
        data_final[i] = (
            data_planet[i] * (1.0 - alpha) +
            sentinel_matched[i] * alpha
        )

    # ── Salva ──
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tif = out_dir / f"{pair.label}_limpo.tif"
    profile.update(count=n_bands, dtype="float32")

    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(data_final)
    stats["output"] = str(out_tif)

    if save_mask:
        mask_tif = out_dir / f"{pair.label}_mascara.tif"
        mask_profile = profile.copy()
        mask_profile.update(count=1, dtype="uint8")
        with rasterio.open(mask_tif, "w", **mask_profile) as dst_m:
            dst_m.write(cloud_raw.astype(np.uint8), 1)
        stats["mask"] = str(mask_tif)

    return stats


def print_results(all_stats: list[dict]):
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
    table.add_column("Output", style="green")

    for s in all_stats:
        pct = f"{s['cloud_pct']:.1f}%"
        replaced = f"{s['pixels_replaced']:,}"
        no_infill = s.get("pixels_no_infill", 0)
        kept = f"{no_infill:,}" if no_infill else "—"
        table.add_row(s.get("label", "—"), pct, replaced, kept, Path(s["output"]).name)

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
        help="Pixels a mais pra erodir ao redor da nuvem, removendo haze (default: 15px)",
    )
    p.add_argument(
        "--feather",
        type=int,
        default=30,
        help="Largura do gradiente de transição entre Planet e Sentinel (default: 30px)",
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
        console.print(f"  {ERR} Provide either [bold]--planet + --sentinel[/bold] or [bold]--planet-dir + --sentinel-dir[/bold]")
        console.print()
        parser.print_help()
        sys.exit(1)

    if has_single and has_batch:
        console.print(f"  {WARN} Both single and batch inputs given — using single pair mode.")
        has_batch = False

    cloud_classes = tuple(int(c.strip()) for c in args.cloud_classes.split(","))
    out_dir = Path(args.output)
    save_mask = not args.no_mask

    pairs: list[ImagePair] = []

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

    console.print(f"  [bold]Pairs:[/bold]    {len(pairs)}")
    console.print(f"  [bold]Output:[/bold]   {out_dir.resolve()}")
    console.print(f"  [bold]Masks:[/bold]    {'yes' if save_mask else 'no'}")
    console.print(f"  [bold]Classes:[/bold]  {cloud_classes}")
    console.print(f"  [bold]Erode:[/bold]    {args.erode}px")
    console.print(f"  [bold]Feather:[/bold]  {args.feather}px")
    console.print()

    all_stats: list[dict] = []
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
            task = progress.add_task("Processing…", total=len(pairs))
            for pair in pairs:
                progress.update(task, description=f"[{ACCENT}]{pair.label}[/{ACCENT}]")
                stats = process_pair(
                    pair, out_dir,
                    save_mask=save_mask,
                    cloud_classes=cloud_classes,
                    erode_px=args.erode,
                    feather_px=args.feather,
                )
                stats["label"] = pair.label
                all_stats.append(stats)
                progress.advance(task)
    else:
        for i, pair in enumerate(pairs, 1):
            print(f"  [{i}/{len(pairs)}] {pair.label}…")
            stats = process_pair(
                pair, out_dir,
                save_mask=save_mask,
                cloud_classes=cloud_classes,
                erode_px=args.erode,
                feather_px=args.feather,
            )
            stats["label"] = pair.label
            all_stats.append(stats)

    elapsed = time.time() - t0

    print_results(all_stats)
    console.print()
    console.print(f"  {OK} Done in [bold]{elapsed:.1f}s[/bold]  →  [link=file://{out_dir.resolve()}]{out_dir.resolve()}[/link]")
    console.print()


if __name__ == "__main__":
    main()